## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import contextlib
import io
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dataset
import preprocess
import tza
from config import save_config
from image import save_image
from util import load_json, save_json


class TilingTests(unittest.TestCase):
  aovs = {'col', 'z'}

  # Preprocesses a target image and input images of the specified sizes [H, W] and strata, whose depth
  # has the position of each pixel, and returns the tiles and the samples of each input image
  def preprocess(self, target_size, input_sizes, tile_size, input_strata=None):
    aovs = self.aovs
    cfg = SimpleNamespace(aovs=aovs, main_aov='col', input_aovs=aovs, target_aovs=aovs, tile_size=tile_size)
    tiles = {}
    output_tza = SimpleNamespace(write=lambda name, tensor, layout, compressed: tiles.update({name: tensor}))
    target_seq = ['seq_ref%s.00']
    input_seqs = [[f'seq_in{i}%s.00'] for i in range(len(input_sizes))]
    with tempfile.TemporaryDirectory() as dir:
      for (name,), (H, W) in zip([target_seq] + input_seqs, [target_size] + input_sizes):
        name = dataset.join_image_name(dir, name)
        h, w = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        save_image(name % '.col' + '.exr', torch.full((3, H, W), 0.18))
        save_image(name % '.z' + '.exr', (h * 256 + w + 1).float().unsqueeze(0))
      samples, _ = preprocess.preprocess_sample_group(torch.device('cpu'), cfg, dir, output_tza,
                                                      input_seqs, target_seq,
                                                      input_strata or [0] * len(input_seqs), None)
    return tiles, [[sample for sample in samples if sample['input'].startswith(input_seq[0] % '')]
                   for input_seq in input_seqs]

  # Returns for each input image the positions [h, w] of the first pixels of the input and the target
  # tile of each of its samples
  def get_tile_origins(self, target_size, input_sizes, tile_size):
    tiles, input_samples = self.preprocess(target_size, input_sizes, tile_size)

    def get_origin(name):
      aovs = self.aovs
      depth = dataset.unpack_image(tiles[name], aovs, dataset.get_channel_indices_by_aov(aovs))['z']
      position = int(depth[0, 0, 0, 0]) - 1
      return position // 256, position % 256

    return [[(get_origin(sample['input']), get_origin(sample['target'])) for sample in samples]
            for samples in input_samples]

  def test_input_tiles_begin_where_the_target_tiles_do(self):
    # Overlapping tiles of a target image and of input images of the same size or 2, 3 and 1.5 times
    # smaller, also of several sizes with the same target tiles: the sizes of the target and the input
    # images and of the tiles, and the number of tiles
    cases = [((12, 12), [(12, 12)], 8, 4), ((12, 12), [(6, 6)], 8, 4), ((18, 30), [(6, 10)], 12, 6),
             ((24, 30), [(16, 20)], 18, 4), ((36, 36), [(36, 36), (18, 18), (12, 12)], 24, 4)]
    for target_size, input_sizes, tile_size, num_tiles in cases:
      with self.subTest(target_size=target_size, input_sizes=input_sizes, tile_size=tile_size):
        tile_origins = self.get_tile_origins(target_size, input_sizes, tile_size)
        for input_size, origins in zip(input_sizes, tile_origins):
          self.assertEqual(len(set(origins)), num_tiles)
          for input_origin, target_origin in origins:
            for i in range(2):
              self.assertEqual(target_origin[i] * input_size[i], input_origin[i] * target_size[i])

  def test_samples_have_the_strata_of_their_inputs(self):
    # 4 tiles of each of 3 input images, of which the first two are variants of each other
    _, input_samples = self.preprocess((12, 12), [(12, 12), (6, 6), (12, 12)], 8, input_strata=[0, 0, 1])
    self.assertEqual([[sample['stratum'] for sample in samples] for samples in input_samples],
                     [[0] * 4, [0] * 4, [1] * 4])

  def test_rejects_tiles_that_cannot_be_aligned(self):
    # The target tiles in the middle would begin at half an input pixel: along both axes, along only one
    # of them, and in only one of the input images
    cases = [((22, 22), [(11, 11)]), ((20, 22), [(10, 11)]), ((22, 20), [(11, 10)]),
             ((22, 22), [(22, 22), (11, 11)])]
    for target_size, input_sizes in cases:
      with self.subTest(target_size=target_size, input_sizes=input_sizes):
        output = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(output):
          self.get_tile_origins(target_size, input_sizes, tile_size=8)
        self.assertIn('cannot be aligned', output.getvalue())


class MetadataTests(unittest.TestCase):
  def setUp(self):
    # The reader keeps its file open
    warnings.filterwarnings('ignore', message=r'unclosed file .*\.tza', category=ResourceWarning)

  # Creates a preprocessed dataset with 3 input sequences and the specified metadata dict (or no
  # metadata.json if None)
  def write_dataset(self, dir, metadata):
    aovs = {'col'}
    cfg = SimpleNamespace(aovs=aovs, main_aov='col', input_aovs=aovs, target_aovs=aovs, tile_size=4,
                          num_timesteps=2, clean_aux=False, aux_results=[], io='cached',
                          preproc_dir=os.path.join(dir, 'preproc'), preproc_version=dataset.PREPROC_VERSION,
                          optional_aovs=set(), optional_aov_prob=0.)
    data_dir = os.path.join(cfg.preproc_dir, 'data.0')
    os.makedirs(data_dir)
    packed = torch.zeros((2, 6, 4, 4), dtype=torch.uint8)
    samples = []
    with tza.Writer(os.path.join(data_dir, 'images.tza')) as output_tza:
      output_tza.write('seq_ref.00#tile_0_0', packed, 'dchw', compressed=True)
      for i in range(3):
        name = f'seq_in{i}.00#tile_0_0'
        output_tza.write(name, packed, 'dchw', compressed=True)
        samples.append({'input': name, 'target': 'seq_ref.00#tile_0_0', 'stratum': i})
    save_json(os.path.join(data_dir, 'samples.json'), samples)
    if metadata is not None:
      save_json(os.path.join(data_dir, 'metadata.json'), metadata)
    save_config(data_dir, cfg)
    return cfg

  def test_preprocessing_drops_camera_metadata(self):
    # Image metadata with the camera, which training does not use
    with tempfile.TemporaryDirectory() as dir:
      save_json(os.path.join(dir, 'image.json'),
                {'exposure': 2.0, 'jitterOffset': [0.25, -0.125], 'motionScale': [1.0, 1.0],
                 'cameraNear': 0.1, 'cameraFar': 100.0, 'cameraPosition': [0., 0., 0.],
                 'cameraForward': [0., 0., 1.], 'cameraRight': [1., 0., 0.], 'cameraUp': [0., 1., 0.]})
      metadata = dataset.load_image_metadata(os.path.join(dir, 'image'))
    self.assertEqual(preprocess.preprocess_image_metadata(metadata), {'jitter_offset': [0.25, -0.125]})

  def test_metadata_is_packed_into_shared_tensors_and_not_mutated(self):
    jitter = [[0.25, -0.125], [-0.5, 0.5]]
    exposure = [1.0, 1.5]
    metadata = {
      'seq_ref.00': {'jitter_offset': jitter}, # target-only entry, should be ignored
      'seq_in0.00': {'exposure': exposure, 'jitter_offset': jitter},
      'seq_in1.00': {'exposure': [2.0, 2.5]},  # partial keys
      # seq_in2.00 has no metadata entry
    }
    with tempfile.TemporaryDirectory() as dir:
      cfg = self.write_dataset(dir, metadata)
      valid = dataset.ValidationDataset(cfg, 'data')
      self.assertEqual(valid.metadata_indices.tolist(), [0, 1, -1])
      self.assertTrue(valid.metadata_indices.is_shared())
      for tensor, row_indices in valid.metadata_tensors.values():
        self.assertTrue(tensor.is_shared())
        if row_indices is not None:
          self.assertTrue(row_indices.is_shared())

      # Validation returns the exact metadata tensors
      sample0 = valid[0]
      self.assertEqual(set(sample0['input']), {'col', 'exposure', 'jitter_offset'})
      self.assertTrue(torch.equal(sample0['input']['exposure'],
                                  torch.tensor(exposure).view(2, 1, 1, 1)))
      self.assertTrue(torch.equal(sample0['input']['jitter_offset'],
                                  torch.tensor(jitter).view(2, 2, 1, 1)))
      self.assertEqual(set(sample0['target']), {'col'})

      sample1 = valid[1]
      self.assertEqual(set(sample1['input']), {'col', 'exposure'})
      self.assertTrue(torch.equal(sample1['input']['exposure'],
                                  torch.tensor([2.0, 2.5]).view(2, 1, 1, 1)))

      sample2 = valid[2]
      self.assertEqual(set(sample2['input']), {'col'})

      # Training flips/transposes metadata in-place without mutating the shared tensors
      train = dataset.TrainingDataset(cfg, 'data')
      before = {k: v[0].clone() for k, v in train.metadata_tensors.items()}
      for _ in range(16):
        _ = train[0]
      for k, (tensor, _) in train.metadata_tensors.items():
        self.assertTrue(torch.equal(tensor, before[k]))

  def test_samples_are_packed_into_shared_tensors(self):
    with tempfile.TemporaryDirectory() as dir:
      cfg = self.write_dataset(dir, None)
      valid = dataset.ValidationDataset(cfg, 'data')
      indices = valid.images.get_indices()
      expected = [[indices[f'seq_in{i}.00#tile_0_0'], indices['seq_ref.00#tile_0_0']] for i in range(3)]
      self.assertEqual(valid.image_indices.tolist(), expected)
      self.assertEqual(valid.sample_strata.tolist(), [0, 1, 2])
      for tensor in [valid.image_indices, valid.sample_strata, valid.images._entries]:
        self.assertTrue(tensor.is_shared())

  def test_rejects_invalid_samples(self):
    with tempfile.TemporaryDirectory() as dir:
      cfg = self.write_dataset(dir, None)
      samples_filename = os.path.join(cfg.preproc_dir, 'data.0', 'samples.json')
      samples = load_json(samples_filename)
      for key, value in [('stratum', None), ('stratum', [0]), ('stratum', 1.5), ('input', 'missing'),
                         ('target', None)]:
        with self.subTest(key=key, value=value):
          save_json(samples_filename, [samples[0] | {key: value}] + samples[1:])
          with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
            dataset.ValidationDataset(cfg, 'data')

  def test_missing_metadata_file(self):
    with tempfile.TemporaryDirectory() as dir:
      cfg = self.write_dataset(dir, None)
      sample = dataset.ValidationDataset(cfg, 'data')[0]
      self.assertEqual(set(sample['input']), {'col'})


if __name__ == '__main__':
  unittest.main()
