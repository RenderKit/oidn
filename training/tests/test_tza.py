## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tza


class TensorArchiveTests(unittest.TestCase):
  def setUp(self):
    # The reader keeps its file open
    warnings.filterwarnings('ignore', message=r'unclosed file .*\.tza', category=ResourceWarning)
    torch.manual_seed(3)
    self.tensors = {'float32': torch.randn(3, 5, 7),
                    'float16': torch.randn(2, 3, 4, 6).to(torch.float16),
                    'int8':    torch.randint(-128, 128, (4, 9), dtype=torch.int8),
                    'uint8':   torch.randint(0, 256, (11,), dtype=torch.uint8),
                    'int4':    torch.randint(-8, 8, (3, 5), dtype=torch.int8)}

  # Writes the tensors to an archive in a directory, compressed and not, and returns its filename
  def write(self, dir):
    filename = os.path.join(dir, 'tensors.tza')
    with tza.Writer(filename) as writer:
      for name, tensor in self.tensors.items():
        for compressed in [False, True]:
          writer.write(f'{name}.{compressed}', tensor, 'x' * tensor.dim(), compressed=compressed,
                       dtype=(tza.int4 if name == 'int4' else None))
    return filename

  def check(self, reader):
    self.assertEqual(len(reader), 2 * len(self.tensors))
    indices = reader.get_indices()
    for name, expected in self.tensors.items():
      for compressed in [False, True]:
        with self.subTest(name=name, compressed=compressed), warnings.catch_warnings():
          warnings.simplefilter('error') # a tensor of a buffer that is not writable warns
          index = indices[f'{name}.{compressed}']
          tensor, layout = reader[index]
          self.assertEqual(reader.get_shapes([index]), [tuple(expected.shape)])
          self.assertEqual((tensor.dtype, layout), (expected.dtype, 'x' * expected.dim()))
          self.assertTrue(torch.equal(tensor, expected))

          # The tensor can be written, which does not change the archive
          tensor.zero_()
          self.assertTrue(torch.equal(reader[index][0], expected))

  def test_reads_what_was_written(self):
    with tempfile.TemporaryDirectory() as dir:
      self.check(tza.Reader(self.write(dir)))

  def test_reads_with_direct_io(self):
    with tempfile.TemporaryDirectory() as dir:
      filename = self.write(dir)
      try:
        os.close(os.open(filename, os.O_RDONLY | os.O_DIRECT))
      except OSError:
        self.skipTest('the file system has no direct I/O')
      self.check(tza.Reader(filename, direct_io=True))

  def test_rejects_truncated_data(self):
    with tempfile.TemporaryDirectory() as dir:
      filename = self.write(dir)
      reader = tza.Reader(filename)
      index = reader.get_indices()['float16.True']
      os.truncate(filename, 64)
      with self.assertRaises(IOError):
        reader[index]

  def test_rejects_duplicate_names(self):
    with tempfile.TemporaryDirectory() as dir:
      filename = os.path.join(dir, 'tensors.tza')
      with tza.Writer(filename) as writer:
        for _ in range(2):
          writer.write('x', self.tensors['float32'], 'xxx')
      with self.assertRaises(ValueError):
        tza.Reader(filename).get_indices()

if __name__ == '__main__':
  unittest.main()
