## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import OpenImageIO as oiio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import package
from dataset import get_image_sample_groups, load_image_metadata
from image import load_image


def write_exr(path, value):
  spec = oiio.ImageSpec(5, 3, 3, oiio.HALF)
  output = oiio.ImageOutput.create(str(path))
  output.open(str(path), spec)
  output.write_image(np.full((3, 5, 3), value, np.float32))
  output.close()


class PackageTests(unittest.TestCase):
  def setUp(self):
    self.dir = tempfile.TemporaryDirectory()
    self.root = Path(self.dir.name)
    package._get_packaged_files.cache_clear()

  def tearDown(self):
    self.dir.cleanup()

  # Writes a sequence of an input and a reference with their metadata, extracted, and returns
  # the data of its files by name
  def write_sequence(self, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for kind, value in (('01spp', 1.), ('ref', 2.)):
      for frame in range(2):
        image = directory/f'{name}_{kind}.col.{frame}.exr'
        write_exr(image, value + frame)
        metadata = directory/f'{name}_{kind}.{frame}.json'
        metadata.write_text(f'{{"exposure": {value + frame}}}')
        files[image.name] = image.read_bytes()
        files[metadata.name] = metadata.read_bytes()
    return files

  def pack(self, directory, groups, compression=zipfile.ZIP_STORED):
    for package_name, names in groups.items():
      with zipfile.ZipFile(directory/package_name, 'w', compression) as archive:
        for name in names:
          archive.write(directory/name, name)
          (directory/name).unlink()

  def sample_groups(self, root):
    groups = get_image_sample_groups(str(root), {'col'}, {'col'})
    return [(name, inputs, target, input_strata) for name, inputs, target, input_strata in groups]

  def test_packages_read_as_extracted(self):
    extracted = self.root/'extracted'
    files = self.write_sequence(extracted/'a', 'a')
    self.write_sequence(extracted/'b', 'b')
    expected_groups = self.sample_groups(extracted)
    self.assertEqual([name for name, _, _, _ in expected_groups], ['a/a', 'b/b'])

    # The same files, packaged in different groupings, compressed or not, and mixed with
    # extracted files
    for compression in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
      with self.subTest(compression=compression):
        root = self.root/f'packaged{compression}'
        self.write_sequence(root/'a', 'a')
        self.write_sequence(root/'b', 'b')
        names = sorted(files)
        self.pack(root/'a', {'x.zip': names[:3], 'y.zip': names[3:]}, compression)
        self.pack(root/'b', {'b.ref.zip': [n.replace('a_', 'b_') for n in names if '_ref' in n]},
                  compression)

        self.assertEqual(self.sample_groups(root), expected_groups)
        for name, data in files.items():
          path = str(root/'a'/name)
          self.assertTrue(package.isfile(path))
          self.assertEqual(package.read_file(path), data)
          if name.endswith('.exr'):
            self.assertTrue(torch.equal(load_image(path)[0], load_image(str(extracted/'a'/name))[0]))
          else:
            self.assertEqual(load_image_metadata(path[:-len('.json')]),
                             load_image_metadata(str(extracted/'a'/name)[:-len('.json')]))
        self.assertFalse(package.isfile(str(root/'a'/'missing.exr')))

  def test_nested_local_paths(self):
    directory = self.root/'a'
    files = self.write_sequence(directory, 'a')
    names = sorted(name for name in files if name.endswith('.exr'))
    self.pack(directory, {'a.zip': names})
    with package.local_path(str(directory/names[0])) as first:
      with package.local_path(str(directory/names[1])) as second:
        self.assertNotEqual(first, second)
        self.assertEqual(Path(second).read_bytes(), files[names[1]])
      self.assertEqual(Path(first).read_bytes(), files[names[0]])
    with package.local_path(str(directory/names[2])) as third:
      self.assertEqual(Path(third).read_bytes(), files[names[2]])

  def test_extracted_file_takes_the_place_of_packaged(self):
    directory = self.root/'a'
    self.write_sequence(directory, 'a')
    (directory/'a_ref.0.json').write_text('{"exposure": 7}')
    with zipfile.ZipFile(directory/'a.zip', 'w') as archive:
      archive.writestr('a_ref.0.json', '{"exposure": 3}')
    self.assertEqual(package.read_file(str(directory/'a_ref.0.json')), b'{"exposure": 7}')
    self.assertEqual(package.find_files(str(self.root), '*.0.json').count(str(directory/'a_ref.0.json')), 1)

  def test_incomplete_packages_are_ignored(self):
    directory = self.root/'a'
    directory.mkdir()
    (directory/'a.ref.zip.part').write_bytes(b'PK\x03\x04 incomplete')
    self.assertEqual(package.find_files(str(self.root), '*'), [str(directory/'a.ref.zip.part')])
    self.assertEqual(self.sample_groups(self.root), [])

  def test_invalid_packages_are_rejected(self):
    cases = {
      'directories': [('a/b.0.json', '{}')],
      'duplicates': [('b.0.json', '{}'), ('b.0.json', '{}')],
    }
    for name, entries in cases.items():
      with self.subTest(name=name):
        directory = self.root/name
        directory.mkdir()
        for i, (entry, data) in enumerate(entries):
          with zipfile.ZipFile(directory/f'{i}.zip', 'w') as archive:
            archive.writestr(entry, data)
        with self.assertRaises(ValueError):
          package.find_files(str(directory), '*')


if __name__ == '__main__':
  unittest.main()
