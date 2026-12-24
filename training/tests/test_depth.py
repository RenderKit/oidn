## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import itertools
import math
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dataset
import infer
import loss
import model
import preprocess
import tza
from color import smooth_autoexposure
from config import get_input_aovs, get_loss_aovs, save_config
from filtering import dilate
from geometry import *
from image import save_image
from util import save_json


class DepthPreprocessingTests(unittest.TestCase):
  def setUp(self):
    # The archive reader of a dataset keeps its file open
    warnings.filterwarnings('ignore', message=r'unclosed file .*images\.tza', category=ResourceWarning)

  def save(self, dir, depth):
    name = dataset.join_image_name(dir, 'image%s')
    save_image(name % '.col' + '.exr', torch.ones(3, 2, 2))
    save_image(name % '.z' + '.exr', torch.tensor(depth).reshape(1, 2, 2))
    return name

  def test_loads_linear_depth(self):
    # Infinite depth becomes the largest finite value
    max_depth = torch.finfo(torch.float).max
    with tempfile.TemporaryDirectory() as dir:
      name = self.save(dir, [0.5, 4., float('inf'), max_depth])
      image, _ = dataset.load_image_aovs(name, {'col', 'z'})
      self.assertEqual(image[3].flatten().tolist(), [0.5, 4., max_depth, max_depth])

  def test_channels_are_loaded_in_their_order(self):
    # The motion vectors with depth come before the forward motion vectors, as in the channel list
    aovs = {'col', 'z', 'mvzb', 'mvf'}
    with tempfile.TemporaryDirectory() as dir:
      name = self.save(dir, [0.5, 0.5, 0.5, 0.5])
      save_image(name % '.mvb' + '.exr', torch.tensor([3., 4., 5.]).reshape(3, 1, 1).expand(3, 2, 2))
      save_image(name % '.mvf' + '.exr', torch.tensor([6., 7., 0.]).reshape(3, 1, 1).expand(3, 2, 2))
      image, _ = dataset.load_image_aovs(name, aovs)
    channels = dataset.get_aov_channels(aovs)
    expected = {'col.r': 1., 'z': 0.5, 'mvzb.x': 3., 'mvzb.y': 4., 'mvzb.z': 5., 'mvf.x': 6., 'mvf.y': 7.}
    self.assertEqual(image.shape[0], len(channels))
    for channel, value in expected.items():
      self.assertEqual(image[channels.index(channel)].unique().tolist(), [value], channel)

  def test_loads_disocclusion_masks(self):
    # The masks come after the motion vectors, and they are fractions of the pixel
    aovs = {'col', 'mvf', 'docb', 'docf'}
    with tempfile.TemporaryDirectory() as dir:
      name = dataset.join_image_name(dir, 'image%s')
      save_image(name % '.col' + '.exr', torch.ones(3, 2, 2))
      save_image(name % '.mvf' + '.exr', torch.full((3, 2, 2), 2.))
      save_image(name % '.docb' + '.exr', torch.tensor([0., 0.25, 1., 1.5]).reshape(1, 2, 2))
      save_image(name % '.docf' + '.exr', torch.tensor([-0.5, 0.75, 1., 0.]).reshape(1, 2, 2))
      image, num_channels = dataset.load_image_aovs(name, aovs)
    self.assertEqual(dataset.get_aov_channels(aovs)[3:], ['mvf.x', 'mvf.y', 'docb', 'docf'])
    self.assertEqual((num_channels['docb'], num_channels['docf']), (1, 1))
    self.assertEqual(image[5].flatten().tolist(), [0., 0.25, 1., 1.])
    self.assertEqual(image[6].flatten().tolist(), [0., 0.75, 1., 0.])

  def test_loads_depth_that_is_not_positive_as_infinite_depth(self):
    # Zero, negative and NaN depth is invalid: it becomes the largest finite value, like infinite depth
    max_depth = torch.finfo(torch.float).max
    with tempfile.TemporaryDirectory() as dir:
      infinite, _ = dataset.load_image_aovs(self.save(dir, [1., 2., 3., float('inf')]), {'col', 'z'})
    for value in [0., -0., -1e-30, -1., -max_depth, float('-inf'), float('nan')]:
      with self.subTest(value=value), tempfile.TemporaryDirectory() as dir:
        image, _ = dataset.load_image_aovs(self.save(dir, [1., 2., 3., value]), {'col', 'z'})
        self.assertEqual(image[3].flatten().tolist(), [1., 2., 3., max_depth])
        self.assertTrue(torch.equal(image, infinite))

  def test_loads_depth_as_the_main_aov_as_it_is(self):
    # Only auxiliary depth is invalid if it is not positive: the depth that a result filters keeps its
    # values, except those that are not finite, which loading replaces in every image
    max_depth = torch.finfo(torch.float).max
    with tempfile.TemporaryDirectory() as dir:
      image, _ = dataset.load_image_aovs(self.save(dir, [0.5, 0., -1., float('nan')]), {'z'})
      self.assertEqual(image[0].flatten().tolist(), [0.5, 0., -1., 0.])
      image, _ = dataset.load_image_aovs(self.save(dir, [4., float('-inf'), float('inf'), -0.]), {'z'})
      self.assertEqual(image[0].flatten().tolist(), [4., -max_depth, max_depth, 0.])

  # Returns the AOVs of a preprocessed image sequence (DCHW)
  def unpack(self, image, aovs):
    return dataset.unpack_image(image, aovs, dataset.get_channel_indices_by_aov(aovs))

  def test_packed_image_has_the_bytes_of_its_channels(self):
    # From the lowest to the highest byte of each channel: 2 of the color in FP16, 4 of the depth in FP32
    aovs = {'col', 'z'}
    image = torch.tensor([1., 2., 3., 4.]).view(4, 1, 1)
    packed = dataset.pack_image(image, aovs)
    self.assertEqual((packed.dtype, tuple(packed.shape)), (torch.uint8, (3 * 2 + 4, 1, 1)))
    self.assertEqual(packed.flatten().tolist(), [0x00, 0x3C, 0x00, 0x40, 0x00, 0x42, 0x00, 0x00, 0x80, 0x40])

  def test_packed_image_keeps_all_bits(self):
    # The depth stays in FP32 and the other channels are converted to FP16, whatever their bytes are:
    # here also the bits of zero, not a number, infinite and denormal values of FP16 in the depth
    aovs = {'col', 'z', 'mvzb'}
    channels = dataset.get_aov_channels(aovs)
    torch.manual_seed(5)
    image = torch.randn(len(channels), 4, 6) * 100.
    bits = [0x00000000, 0x00000001, 0x007FFFFF, 0x3F800000, 0x3F807E00, 0x3F807C01, 0x3F80FC00,
            0x7C014000, 0x7E000001, 0x7F7FFFFF, 0x47800000, 0x0D000000]
    depth = torch.cat((torch.tensor(bits, dtype=torch.int32).view(torch.float32),
                       torch.rand(12) * 10. ** torch.linspace(-30., 30., 12)))
    image[channels.index('z')] = depth.view(4, 6)

    packed = dataset.pack_image(image, aovs)
    self.assertEqual((packed.dtype, tuple(packed.shape)), (torch.uint8, (6 * 2 + 4, 4, 6)))
    record = self.unpack(torch.stack((packed, packed)), aovs)
    self.assertEqual({aov: (x.dtype, tuple(x.shape)) for aov, x in record.items()},
                     {'col': (torch.float16, (2, 3, 4, 6)), 'z': (torch.float32, (2, 1, 4, 6)),
                      'mvzb': (torch.float16, (2, 3, 4, 6))})
    for t in range(2):
      self.assertTrue(torch.equal(record['z'][t, 0].contiguous().view(torch.int32),
                                  depth.view(4, 6).view(torch.int32)))
      self.assertTrue(torch.equal(record['col'][t], image[:3].to(torch.float16)))
      self.assertTrue(torch.equal(record['mvzb'][t], image[4:].to(torch.float16)))

  def test_packed_image_has_only_finite_values(self):
    # Values beyond the range of the data type become its largest ones, and those that are not numbers 0
    aovs = {'col', 'z'}
    image = torch.tensor([1e6, -1e6, float('nan'), float('inf')]).view(4, 1, 1)
    record = self.unpack(dataset.pack_image(image, aovs).unsqueeze(0), aovs)
    self.assertEqual(record['col'].flatten().tolist(), [65504., -65504., 0.])
    self.assertEqual(record['z'].flatten().tolist(), [torch.finfo(torch.float).max])

  def test_unpacks_the_channels_in_the_specified_order(self):
    # Training permutes the color channels and takes a part of the AOVs
    aovs = {'col', 'z', 'mvzb'}
    torch.manual_seed(5)
    image = torch.rand(7, 4, 6)
    packed = dataset.pack_image(image, aovs).unsqueeze(0)
    record = dataset.unpack_image(packed, aovs, {'col': [2, 0, 1], 'mvzb': [5, 4, 6]})
    self.assertEqual(set(record), {'col', 'mvzb'})
    self.assertTrue(torch.equal(record['col'][0], image[[2, 0, 1]].to(torch.float16)))
    self.assertTrue(torch.equal(record['mvzb'][0], image[[5, 4, 6]].to(torch.float16)))

  def test_applies_exposure_only(self):
    # The depth and the depth delta of the motion are not scaled
    aovs = {'col', 'z', 'mvzb'}
    cfg = SimpleNamespace(aovs=aovs)
    image = torch.ones(len(dataset.get_aov_channels(aovs)), 2, 2)
    image[3] = 2. ** 17 # beyond the range of FP16
    image = preprocess.preprocess_image(cfg, image, aovs, exposure=3.)
    record = self.unpack(image.unsqueeze(0), aovs)
    self.assertEqual(record['col'].unique().tolist(), [3.])
    self.assertEqual(record['z'].unique().tolist(), [2. ** 17])
    self.assertEqual(record['mvzb'].unique().tolist(), [1.])

  def test_sequence(self):
    # Three frames of constant color and depth: the target images give the exposure that is baked
    # into all images, the input images the exposure of each frame
    target_colors, input_colors, depths = [0.5, 0.25, 0.5], [0.36, 0.18, 0.09], [8., 2., 1.]
    aovs = {'col', 'z', 'mvzb'}
    cfg = SimpleNamespace(aovs=aovs, main_aov='col', input_aovs=aovs, target_aovs=aovs, tile_size=4)
    tensors = {}
    output_tza = SimpleNamespace(
      write=lambda name, tensor, layout, compressed: tensors.update({name: tensor}))
    with tempfile.TemporaryDirectory() as dir:
      for prefix, colors in [('ref', target_colors), ('in', input_colors)]:
        for t, (color, depth) in enumerate(zip(colors, depths)):
          name = dataset.join_image_name(dir, f'seq_{prefix}%s.{t:02d}')
          save_image(name % '.col' + '.exr', torch.full((3, 4, 4), color))
          save_image(name % '.z' + '.exr', torch.full((1, 4, 4), depth))
          save_image(name % '.mvb' + '.exr', torch.full((3, 4, 4), 0.5))
      samples, metadata = preprocess.preprocess_sample_group(
        torch.device('cpu'), cfg, dir, output_tza, [[f'seq_in%s.{t:02d}' for t in range(3)]],
        [f'seq_ref%s.{t:02d}' for t in range(3)], [0], None)

    self.assertEqual(samples, [{'input': 'seq_in.00#tile_0_0', 'target': 'seq_ref.00#tile_0_0',
                                'stratum': 0}])
    exposure = 0.18 / target_colors[1]
    for name, colors in [('seq_ref.00#tile_0_0', target_colors), ('seq_in.00#tile_0_0', input_colors)]:
      image = tensors[name]
      self.assertEqual((image.dtype, tuple(image.shape)), (torch.uint8, (3, 6 * 2 + 4, 4, 4)))
      record = self.unpack(image, aovs)
      for t in range(3):
        torch.testing.assert_close(record['col'][t].float(), torch.full((3, 4, 4), colors[t] * exposure),
                                   rtol=1e-3, atol=0., msg=f'{name} {t}')
        self.assertEqual(record['z'][t].unique().tolist(), [depths[t]], f'{name} {t}')
        self.assertEqual(record['mvzb'][t].unique().tolist(), [0.5], f'{name} {t}')

    # The exposures of the input frames are relative to the baked one
    self.assertEqual(set(metadata), {'seq_in.00'})
    self.assertEqual(set(metadata['seq_in.00']), {'exposure'})
    expected_exposure = None
    for t in range(3):
      expected_exposure = smooth_autoexposure(0.18 / input_colors[t], expected_exposure)
      self.assertAlmostEqual(metadata['seq_in.00']['exposure'][t], expected_exposure / exposure, places=4)

  def test_selects_the_aovs_of_the_input_and_target_images(self):
    # The target images have the main AOV and the AOVs of the loss: the disocclusion masks that are
    # specified, and in a temporal dataset without the backward one, the depth and the motion vectors.
    # None is added. The input images never have the masks. With clean auxiliary AOVs the target images
    # have all AOVs, and the input images only the main AOV.
    for masks, loss_aovs in [(set(), {'z', 'mvzb'}), ({'docb'}, {'docb'}),
                             ({'docb', 'docf'}, {'docb', 'docf'}), ({'docf'}, {'docf', 'z', 'mvzb'})]:
      for num_timesteps, clean_aux in itertools.product([1, 3], [False, True]):
        with self.subTest(masks=masks, num_timesteps=num_timesteps, clean_aux=clean_aux):
          aovs = {'col', 'z', 'mvzb'} | masks
          cfg = SimpleNamespace(aovs=aovs, num_timesteps=num_timesteps, clean_aux=clean_aux)
          input_aovs, target_aovs = preprocess.get_input_target_aovs(cfg)
          self.assertEqual(input_aovs, {'col'} if clean_aux else {'col', 'z', 'mvzb'})
          target_loss_aovs = loss_aovs if num_timesteps > 1 else masks
          self.assertEqual(target_aovs, aovs if clean_aux else {'col'} | target_loss_aovs)
          self.assertEqual(aovs, {'col', 'z', 'mvzb'} | masks) # the specified AOVs stay as they are

  # Preprocesses a sequence of 4x4 images into a dataset in a directory, and returns the configuration
  # for loading it with the names of its input and target images. The target images also have the AOVs
  # of the loss: the disocclusion mask, or without it, the depth and the motion vectors if the sequence
  # has several frames.
  def preprocess_dataset(self, dir, num_frames=3, clean_aux=False, docb=True, invalid_depth=None):
    aovs = {'col', 'z', 'mvzb'} | ({'docb'} if docb else set())
    cfg = SimpleNamespace(aovs=aovs, main_aov='col', tile_size=4, num_timesteps=num_frames,
                          clean_aux=clean_aux, aux_results=[], io='cached',
                          preproc_dir=os.path.join(dir, 'preproc'), preproc_version=dataset.PREPROC_VERSION,
                          optional_aovs=set(), optional_aov_prob=0.)
    cfg.input_aovs, cfg.target_aovs = preprocess.get_input_target_aovs(cfg)
    torch.manual_seed(7)
    names = {}
    for prefix in ['ref', 'in']:
      names[prefix] = [f'seq_{prefix}%s.{t:02d}' for t in range(num_frames)]
      for name in names[prefix]:
        name = dataset.join_image_name(dir, name)
        save_image(name % '.col' + '.exr', torch.rand(3, 4, 4))
        depth = torch.rand(1, 4, 4) * 100. + 0.1
        if invalid_depth is not None:
          depth[0, 0] = torch.tensor(invalid_depth) # the first row of every image
        save_image(name % '.z'   + '.exr', depth)
        save_image(name % '.mvb' + '.exr', torch.rand(3, 4, 4) - 0.5)
        if prefix == 'ref':
          save_image(name % '.docb' + '.exr', torch.rand(1, 4, 4))
    data_dir = os.path.join(cfg.preproc_dir, 'data.0')
    os.makedirs(data_dir)
    with tza.Writer(os.path.join(data_dir, 'images.tza')) as output_tza:
      samples, metadata = preprocess.preprocess_sample_group(
        torch.device('cpu'), cfg, dir, output_tza, [names['in']], names['ref'], [0], None)
    save_json(os.path.join(data_dir, 'samples.json'), samples)
    save_json(os.path.join(data_dir, 'metadata.json'), metadata)
    save_config(data_dir, cfg)
    return cfg, names

  def test_dataset_has_the_depth_of_the_images(self):
    # The depth is that of the input images, bit by bit. The target has only the AOVs of the loss.
    with tempfile.TemporaryDirectory() as dir:
      cfg, names = self.preprocess_dataset(dir)
      sample = dataset.ValidationDataset(cfg, 'data')[0]
      input_aovs = get_input_aovs(cfg.aovs)
      channels = dataset.get_aov_channels(input_aovs)
      record = sample['input']
      images = torch.stack([dataset.load_image_aovs(dataset.join_image_name(dir, name), input_aovs)[0]
                            for name in names['in']])
      depth = images[:, [channels.index('z')]]
      self.assertEqual(record['z'].dtype, torch.float32)
      self.assertTrue(torch.equal(record['z'], depth))
      self.assertFalse(torch.equal(record['z'], depth.to(torch.float16).float()))
      self.assertEqual(record['mvzb'].dtype, torch.float16)
      self.assertTrue(torch.equal(record['mvzb'], images[:, -3:].to(torch.float16)))
      self.assertEqual(set(sample['target']), {'col', 'docb'})

      # Training flips and transposes the tiles, which keeps the values of the depth
      record = dataset.TrainingDataset(cfg, 'data')[0]['input']
      self.assertEqual(record['z'].dtype, torch.float32)
      self.assertTrue(torch.equal(record['z'].flatten(1).sort(dim=1).values,
                                  sample['input']['z'].flatten(1).sort(dim=1).values))

  def test_dataset_has_depth_that_is_not_positive_as_infinite_depth(self):
    # Images with invalid depth are preprocessed like those of a sky at infinite depth: the input images,
    # and the target images too, which have the depth if they have no disocclusion mask
    for docb in [True, False]:
      with self.subTest(docb=docb), tempfile.TemporaryDirectory() as dir:
        cfg, _ = self.preprocess_dataset(dir, docb=docb, invalid_depth=[0., -1., float('nan'), float('-inf')])
        sample = dataset.ValidationDataset(cfg, 'data')[0]
        self.assertEqual('z' in sample['target'], not docb)
        for record in [sample['input']] + ([] if docb else [sample['target']]):
          depth = record['z']
          self.assertEqual(tuple(depth.shape), (3, 1, 4, 4))
          self.assertTrue(torch.all(depth[..., 0, :] == torch.finfo(torch.float).max))
          self.assertTrue(torch.all((depth[..., 1:, :] >= 0.1) & (depth[..., 1:, :] <= 100.1)))

  # Returns an image (DCHW) flipped and transposed like training does
  def transform(self, image, flip_h, flip_w, transpose):
    image = torch.flip(image, dims=[2]) if flip_h else image
    image = torch.flip(image, dims=[3]) if flip_w else image
    return torch.swapaxes(image, 2, 3) if transpose else image

  def test_dataset_has_the_disocclusion_mask_of_the_target_images(self):
    # Only the target has the mask, which is that of the images in FP16
    with tempfile.TemporaryDirectory() as dir:
      cfg, names = self.preprocess_dataset(dir)
      sample = dataset.ValidationDataset(cfg, 'data')[0]
      docb = torch.stack([dataset.load_image_aovs(dataset.join_image_name(dir, name), {'col', 'docb'})[0][3:]
                          for name in names['ref']])
      self.assertNotIn('docb', sample['input'])
      self.assertEqual(sample['target']['docb'].dtype, torch.float16)
      self.assertTrue(torch.equal(sample['target']['docb'], docb.to(torch.float16)))

      # Training flips and transposes the tiles and permutes the color channels: the mask is transformed
      # like the color of the target
      target = sample['target']
      found = set()
      for _ in range(16):
        record = dataset.TrainingDataset(cfg, 'data')[0]['target']
        color = record['col'].sort(dim=1).values
        matches = [flips for flips in itertools.product([False, True], repeat=3)
                   if torch.equal(self.transform(target['col'], *flips).sort(dim=1).values, color)]
        self.assertEqual(len(matches), 1)
        self.assertTrue(torch.equal(record['docb'], self.transform(target['docb'], *matches[0])))
        found.add(matches[0])
      self.assertGreater(len(found), 1)

  def test_dataset_needs_the_aovs_of_the_loss(self):
    # The masks are AOVs of the loss, and not of the input images, which inference gets. Without the
    # backward mask, the temporal loss uses the depth and the motion vectors of the target images instead,
    # which the loss of a non-temporal training does not use.
    aovs = {'col', 'z', 'mvzb', 'docb', 'docf'}
    for temporal in [False, True]:
      self.assertEqual(get_loss_aovs(aovs, temporal), {'docb', 'docf'})
      self.assertEqual(get_loss_aovs({'col', 'alb', 'nrm'}, temporal), set())
    self.assertEqual(get_input_aovs(aovs), {'col', 'z', 'mvzb'})
    self.assertEqual(get_loss_aovs({'col', 'z', 'mvzb'}, temporal=True), {'z', 'mvzb'})
    self.assertEqual(get_loss_aovs({'col', 'z', 'mvzb'}, temporal=False), set())

    # A dataset is not used for a training with the mask if it was preprocessed without it, or if its
    # target images lack it, and not for a training without the mask, as its target images lack the depth
    with tempfile.TemporaryDirectory() as dir:
      cfg, _ = self.preprocess_dataset(dir)
      dataset.ValidationDataset(cfg, 'data') # accepted as preprocessed
      for key in ['aovs', 'target_aovs']:
        data_cfg = SimpleNamespace(**vars(cfg))
        setattr(data_cfg, key, getattr(cfg, key) - {'docb'})
        save_config(os.path.join(cfg.preproc_dir, 'data.0'), data_cfg)
        with self.assertRaises(SystemExit):
          dataset.ValidationDataset(cfg, 'data')
      save_config(os.path.join(cfg.preproc_dir, 'data.0'), cfg)
      with self.assertRaises(SystemExit):
        dataset.ValidationDataset(SimpleNamespace(**dict(vars(cfg), aovs=cfg.aovs - {'docb'})), 'data')

  def test_dataset_without_the_disocclusion_mask_has_the_depth_of_the_target_images(self):
    # The depth of the target images is that of the images, bit by bit, and training transforms it like
    # the color of the target
    with tempfile.TemporaryDirectory() as dir:
      cfg, names = self.preprocess_dataset(dir, docb=False)
      sample = dataset.ValidationDataset(cfg, 'data')[0]
      target = sample['target']
      self.assertEqual(set(target), {'col', 'z', 'mvzb'})
      images = torch.stack([dataset.load_image_aovs(dataset.join_image_name(dir, name), cfg.aovs)[0]
                            for name in names['ref']])
      channels = dataset.get_aov_channels(cfg.aovs)
      self.assertEqual(target['z'].dtype, torch.float32)
      self.assertTrue(torch.equal(target['z'], images[:, [channels.index('z')]]))
      self.assertTrue(torch.equal(target['mvzb'], images[:, -3:].to(torch.float16)))
      for _ in range(8):
        record = dataset.TrainingDataset(cfg, 'data')[0]['target']
        color = record['col'].sort(dim=1).values
        matches = [flips for flips in itertools.product([False, True], repeat=3)
                   if torch.equal(self.transform(target['col'], *flips).sort(dim=1).values, color)]
        self.assertEqual(len(matches), 1)
        self.assertTrue(torch.equal(record['z'], self.transform(target['z'], *matches[0])))

  def test_non_temporal_dataset_has_no_depth_of_the_target_images_for_the_loss(self):
    # The loss of a non-temporal training uses only the main AOV: the target images have the depth and
    # the motion vectors only as clean auxiliary AOVs, which the input gets
    for clean_aux in [False, True]:
      with self.subTest(clean_aux=clean_aux), tempfile.TemporaryDirectory() as dir:
        cfg, names = self.preprocess_dataset(dir, num_frames=1, clean_aux=clean_aux, docb=False)
        self.assertEqual(cfg.target_aovs, cfg.aovs if clean_aux else {'col'})
        name = dataset.join_image_name(dir, names['ref' if clean_aux else 'in'][0])
        image = dataset.load_image_aovs(name, cfg.aovs)[0]
        depth = image[[dataset.get_aov_channels(cfg.aovs).index('z')]].unsqueeze(0)
        for data in [dataset.ValidationDataset(cfg, 'data'), dataset.TrainingDataset(cfg, 'data')]:
          sample = data[0]
          self.assertEqual(set(sample['input']) - {'exposure'}, {'col', 'z', 'mvzb'})
          self.assertEqual(set(sample['target']), {'col'})
          self.assertTrue(torch.equal(sample['input']['z'].flatten().sort().values,
                                      depth.flatten().sort().values))

  def test_clean_auxiliary_aovs_do_not_include_the_disocclusion_mask(self):
    # The input gets the auxiliary AOVs of the target images, but the mask is not an input of the model
    with tempfile.TemporaryDirectory() as dir:
      cfg, _ = self.preprocess_dataset(dir, clean_aux=True)
      for data in [dataset.ValidationDataset(cfg, 'data'), dataset.TrainingDataset(cfg, 'data')]:
        sample = data[0]
        self.assertEqual(set(sample['input']) - {'exposure'}, {'col', 'z', 'mvzb'})
        self.assertEqual(set(sample['target']), {'col', 'docb'})

  def test_clean_auxiliary_aovs_stay_in_the_target_for_the_loss(self):
    # Without the disocclusion mask, the loss uses the depth and the motion vectors of the target images,
    # which the input gets as clean auxiliary AOVs too, transformed alike
    with tempfile.TemporaryDirectory() as dir:
      cfg, _ = self.preprocess_dataset(dir, clean_aux=True, docb=False)
      fn = loss.SpatialTemporalLoss(loss.L1Loss(), 'col', lambda x: x, 3)
      for data in [dataset.ValidationDataset(cfg, 'data')] + [dataset.TrainingDataset(cfg, 'data')] * 8:
        sample = data[0]
        self.assertEqual(set(sample['input']) - {'exposure'}, {'col', 'z', 'mvzb'})
        self.assertEqual(set(sample['target']), {'col', 'z', 'mvzb'})
        for aov in ['z', 'mvzb']:
          self.assertTrue(torch.equal(sample['input'][aov], sample['target'][aov]), aov)

        # The loss of the second frame, with the color of the target as the output
        target, prev_target = ({aov: image[t:t+1].float() for aov, image in sample['target'].items()}
                               for t in [1, 0])
        output, prev_output = ({'col': record['col'], 'dilated_motion': torch.zeros(1, 2, 4, 4),
                                'history_gate_logit': torch.zeros(1, 1, 4, 4)}
                               for record in [target, prev_target])
        total, parts, _ = fn(output, target, prev_output, prev_target, torch.zeros(1, 1, 4, 4))
        self.assertEqual(set(parts), {'spatial', 'temporal', 'temporal_low', 'disocclusion', 'history_gate'})
        self.assertTrue(torch.isfinite(total).item())

  def test_dataset_rejects_other_channels(self):
    # Datasets that were preprocessed with another layout have another number of channels
    with tempfile.TemporaryDirectory() as dir:
      cfg, _ = self.preprocess_dataset(dir)
      filename = os.path.join(cfg.preproc_dir, 'data.0', 'images.tza')
      reader = tza.Reader(filename)
      indices = reader.get_indices()
      images = {name: reader[indices[name]][0] for name in ['seq_in.00#tile_0_0', 'seq_ref.00#tile_0_0']}
      dataset.ValidationDataset(cfg, 'data') # accepted as preprocessed
      with tza.Writer(filename) as output_tza:
        for name, image in images.items():
          output_tza.write(name, image[:, 1:], 'dchw', compressed=True)
      with self.assertRaises(SystemExit):
        dataset.ValidationDataset(cfg, 'data')

  def test_dataset_rejects_other_versions(self):
    # Datasets that were preprocessed with another version, or before there was one, are not used,
    # not even if they are the most recent
    with tempfile.TemporaryDirectory() as dir:
      cfg, _ = self.preprocess_dataset(dir)
      data_dirs = [os.path.join(cfg.preproc_dir, name) for name in ['data.0', 'data.1']]
      os.makedirs(data_dirs[1])
      save_config(data_dirs[1], cfg)
      self.assertEqual(dataset.get_preproc_data_dir(cfg, 'data'), data_dirs[1])
      for version in [dataset.PREPROC_VERSION + 1, dataset.PREPROC_VERSION - 1, None]:
        other_cfg = SimpleNamespace(**vars(cfg))
        if version is None:
          del other_cfg.preproc_version
        else:
          other_cfg.preproc_version = version
        save_config(data_dirs[1], other_cfg)
        self.assertEqual(dataset.get_preproc_data_dir(cfg, 'data'), data_dirs[0])
        save_config(data_dirs[0], other_cfg)
        with self.assertRaises(SystemExit):
          dataset.ValidationDataset(cfg, 'data')
        save_config(data_dirs[0], cfg)


class DisocclusionTests(unittest.TestCase):
  # Returns the mask of an image of constant depth, infinite depth being the largest finite value, as
  # loading makes it
  def mask(self, depth, prev_depth, depth_delta=0.):
    shape = (1, 1, 8, 8)
    max_depth = torch.finfo(torch.float).max
    depth, prev_depth = (torch.full(shape, value).clamp(max=max_depth) for value in [depth, prev_depth])
    return get_disocclusion_mask(depth, torch.full(shape, depth_delta), dilate(prev_depth, mode='min'),
                                 torch.zeros(1, 2, 8, 8))

  def test_depth_change(self):
    self.assertTrue(torch.all(self.mask(2., 2.) == 1.))
    self.assertTrue(torch.all(self.mask(2., 2.01) == 1.))
    self.assertTrue(torch.all(self.mask(2., 2.1) == 0.))
    self.assertTrue(torch.all(self.mask(2., 3., depth_delta=1.) == 1.))

  def test_sky(self):
    inf = float('inf')
    self.assertTrue(torch.all(self.mask(inf, inf) == 1.))
    self.assertTrue(torch.all(self.mask(inf, 2.) == 0.))
    self.assertTrue(torch.all(self.mask(2., inf) == 0.))

  def test_depth_behind_the_previous_camera(self):
    self.assertTrue(torch.all(self.mask(1., 2., depth_delta=-3.) == 0.))

  def test_previous_depth_is_dilated(self):
    # A nearer pixel in the previous frame covers its 3x3 neighborhood
    depth = torch.full((1, 1, 8, 8), 2.)
    prev_depth = depth.clone()
    prev_depth[0, 0, 4, 4] = 1.
    mask = get_disocclusion_mask(depth, torch.zeros_like(depth), dilate(prev_depth, mode='min'),
                                 torch.zeros(1, 2, 8, 8))
    expected = torch.ones(8, 8)
    expected[3:6, 3:6] = 0.
    self.assertTrue(torch.equal(mask[0, 0], expected))

  # The image is the top H rows of a padded tensor, like the input tiles of training, whose size is
  # passed along: the padding is zero, which is no valid depth
  def padded_mask(self, H, image_depth, motion_y=0.):
    input_size = torch.tensor([[H, 8]])
    depth = torch.zeros(1, 1, 8, 8)
    depth[:, :, :H] = image_depth
    prev_dilated_depth = dilate(depth, mode='min', input_size=input_size)
    motion = torch.zeros(1, 2, 8, 8)
    motion[:, 1] = motion_y
    return get_disocclusion_mask(depth, torch.zeros_like(depth), prev_dilated_depth, motion,
                                 input_size=input_size)[0, 0, :H]

  def test_padded_image_has_the_mask_of_the_image_alone(self):
    # The top half of the image is geometry and the bottom half sky in both frames, the padding is zero,
    # and the motion is random, also from outside the image
    torch.manual_seed(11)
    H, W = 6, 5
    image_depth = torch.full((1, 1, H, W), 2.)
    image_depth[..., H // 2:, :] = torch.finfo(torch.float).max
    motion = (torch.rand(1, 2, H, W) - 0.5) * 6.

    def get_mask(padded_size, input_size=None):
      pad = lambda x: F.pad(x, (0, padded_size[1] - W, 0, padded_size[0] - H))
      depth = pad(image_depth)
      return get_disocclusion_mask(depth, torch.zeros_like(depth),
                                   dilate(depth, mode='min', input_size=input_size), pad(motion),
                                   input_size=input_size)[..., :H, :W]

    self.assertTrue(torch.equal(get_mask((8, 8), torch.tensor([[H, W]])), get_mask((H, W))))

  def test_padding_has_no_history(self):
    # Geometry and sky that were below the image in the previous frame are both disoccluded
    for depth in [2., torch.finfo(torch.float).max]:
      with self.subTest(depth=depth):
        mask = self.padded_mask(6, depth, motion_y=2.)
        self.assertTrue(torch.all(mask[:4] == 1.))
        self.assertTrue(torch.all(mask[4:] == 0.))

  def test_thresholds_give_a_channel_each(self):
    # A tensor of thresholds gives the mask of each in a channel, as if it was computed alone, also for a
    # jittered and padded image
    torch.manual_seed(73)
    for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
      for H, W in [(1, 1), (3, 5), (17, 19)]:
        for padded in [False, True]:
          with self.subTest(device=device, size=(H, W), padded=padded):
            depth = 2. + torch.rand(2, 1, H, W, device=device)
            prev_dilated_depth = dilate(2. + torch.rand_like(depth), mode='min')
            depth_delta = torch.rand_like(depth) * 0.2 - 0.1
            motion = torch.rand(2, 2, H, W, device=device) * 4. - 2.
            jitter = torch.rand(2, 2, 1, 1, device=device) - 0.5
            prev_jitter = torch.rand_like(jitter) - 0.5
            size = torch.tensor([[H, W], [max(H - 2, 1), max(W - 2, 1)]], device=device) if padded else None
            args = (depth, depth_delta, prev_dilated_depth, motion, jitter, prev_jitter, size)
            thresholds = [DISOCCLUSION_THRESHOLD, 0.25]
            masks = get_disocclusion_mask(*args, threshold=torch.tensor(thresholds, device=device))
            separate = torch.cat([get_disocclusion_mask(*args, threshold=t) for t in thresholds], dim=1)
            self.assertEqual(tuple(masks.shape), (2, 2, H, W))
            self.assertTrue(torch.equal(masks, separate))
            self.assertTrue(torch.equal(masks[:, :1], get_disocclusion_mask(*args)))
            self.assertTrue(torch.all(masks[:, 0] <= masks[:, 1]).item())

  def test_thresholds_compile_as_one_graph(self):
    depth = torch.full((1, 1, 3, 5), 4.2)
    args = (depth, torch.zeros_like(depth), torch.full_like(depth, 4.), torch.zeros(1, 2, 3, 5))
    thresholds = torch.tensor([DISOCCLUSION_THRESHOLD, 0.25])
    compiled = torch.compile(get_disocclusion_mask, backend='eager', fullgraph=True)
    actual = compiled(*args, threshold=thresholds)
    expected = get_disocclusion_mask(*args, threshold=thresholds)
    self.assertTrue(torch.equal(actual, expected))
    self.assertEqual(expected[0, :, 1, 2].tolist(), [0., 1.]) # 5% farther: valid only at 25%


class DepthSlopeTests(unittest.TestCase):
  # Returns the slope of an image with the specified depth
  def get_slope(self, depth):
    return get_depth_slope(depth, dilate(depth, mode='min'))

  def test_constant_depth_has_no_slope(self):
    # Also the sky, whose infinite depth is the largest finite value
    for depth in [0.5, 2., torch.finfo(torch.float).max, float('inf')]:
      with self.subTest(depth=depth):
        self.assertTrue(torch.all(self.get_slope(torch.full((1, 1, 8, 8), depth)) == 0.))

  def test_surface_has_the_slope_of_its_depth(self):
    # The depth grows by 2% per row and by 1% per column, so the nearest neighbor of a pixel is the one
    # above and to the left of it: the relative changes along the two axes add up
    H, W = 6, 6
    depth = 2. * 1.02**torch.arange(H).view(H, 1) * 1.01**torch.arange(W).view(1, W)
    slope = self.get_slope(depth.view(1, 1, H, W).float())[0, 0]
    close = lambda actual, expected: torch.testing.assert_close(
      actual, torch.full_like(actual, expected), rtol=1e-4, atol=0.)
    close(slope[1:, 1:], 1. - 1. / (1.02 * 1.01))
    # At the edges of the image, the nearest neighbor is along the edge
    close(slope[0, 1:], 1. - 1. / 1.01)
    close(slope[1:, 0], 1. - 1. / 1.02)
    self.assertEqual(slope[0, 0].item(), 0.)

  def test_silhouette_has_the_separation_of_the_surface_behind_it(self):
    # The left half is a surface in front of another: only the pixels behind it next to the silhouette
    # differ from their dilated depth, by 3/4 of their depth
    depth = torch.full((1, 1, 4, 6), 8.)
    depth[..., :3] = 2.
    expected = torch.zeros(4, 6)
    expected[:, 3] = 0.75
    self.assertTrue(torch.equal(self.get_slope(depth)[0, 0], expected))

  def test_sky_behind_a_surface_has_the_largest_slope(self):
    for sky in [torch.finfo(torch.float).max, float('inf')]:
      with self.subTest(sky=sky):
        depth = torch.full((1, 1, 4, 6), sky)
        depth[..., :3] = 3.
        expected = torch.zeros(4, 6)
        expected[:, 3] = 1.
        self.assertTrue(torch.equal(self.get_slope(depth)[0, 0], expected))

  def test_needs_no_depth_scale(self):
    # Scaling the depth leaves the slope as it is, however small or large the depth gets: bit by bit
    # with a power of two, which is exact
    torch.manual_seed(5)
    depth = torch.rand(1, 1, 16, 16) * 4. + 1.
    slope = self.get_slope(depth)
    self.assertTrue(0. < slope.mean().item() < 1.)
    for scale in [1e-30, 0.01, 1e6, 1e30]:
      with self.subTest(scale=scale):
        torch.testing.assert_close(self.get_slope(depth * scale), slope, rtol=0., atol=1e-6)
    for scale in [2.**-100, 2.**-10, 4., 2.**100]:
      with self.subTest(scale=scale):
        self.assertTrue(torch.equal(self.get_slope(depth * scale), slope))

  def test_padded_image_has_the_slope_of_the_image_alone(self):
    # The image is the top left of a padded tensor, like the input tiles of training, whose size is
    # passed along: the padding is zero, which is no valid depth, and has no slope
    torch.manual_seed(11)
    H, W = 6, 5
    image_depth = torch.rand(1, 1, H, W) * 4. + 1.
    image_depth[..., H // 2:, :] = torch.finfo(torch.float).max
    depth = F.pad(image_depth, (0, 8 - W, 0, 8 - H))
    slope = get_depth_slope(depth, dilate(depth, mode='min', input_size=torch.tensor([[H, W]])))
    self.assertTrue(torch.equal(slope[..., :H, :W], self.get_slope(image_depth)))
    self.assertTrue(torch.all(slope[..., H:, :] == 0.))
    self.assertTrue(torch.all(slope[..., W:] == 0.))


# Inference takes images of any size, and has the model pad them to a size that the network can
# process
class InferenceTests(unittest.TestCase):
  LARGE = 1000. # logit whose sigmoid is exactly 1, or exactly 0 if negative

  def setUp(self):
    torch.manual_seed(73)
    self.kpunet = model.KPUNet({'col', 'z', 'mvzb'}, lambda x: x, num_timesteps=32).eval()

  # Returns an input whose color is the 1-based index of its row, that of its column, and zero
  def get_input(self, H, W, jitter=(0., 0.)):
    row    = torch.arange(1., H + 1.).view(H, 1).expand(H, W)
    column = torch.arange(1., W + 1.).view(1, W).expand(H, W)
    color  = torch.stack((row, column, torch.zeros(H, W)))
    return {'col': color.unsqueeze(0), 'z': torch.rand(1, 1, H, W) + 0.5,
            'mvzb': torch.zeros(1, 3, H, W), 'jitter_offset': torch.tensor(jitter).view(1, 2, 1, 1)}

  # Returns the 1-based index of the nearest input pixel of each output pixel along an axis, clamped
  # to the image
  def get_source(self, size, output_size, jitter=0.):
    source = ((torch.arange(output_size) + 0.5) * (size / output_size) + jitter).floor()
    return source.clamp(0, size - 1) + 1.

  # Returns the size that inference has a model pad the image to
  def get_padded_size(self, kpunet, input, output_size=None):
    return kpunet.get_padded_size(input['col'].shape[-2:] if output_size is None else output_size)

  # Runs the model like inference does and returns its output and history with the input of the
  # network. Without a history the frame is the first one.
  def run_model(self, input, history=None, output_size=None):
    network_input = []
    hook = self.kpunet.feature_extract.register_forward_pre_hook(
      lambda module, args: network_input.append(args[0]))
    with torch.no_grad():
      if history is None:
        history = self.kpunet.get_initial_history(input, output_size)
      output, history = self.kpunet(input, history, output_size=output_size,
                                    padded_output_size=self.get_padded_size(self.kpunet, input, output_size))
    hook.remove()
    return output, history, network_input[0]

  # Returns the logits of a K x K kernel that takes only the tap at the specified offset
  def get_tap(self, K, dh=0, dw=0):
    logits = torch.zeros(1, K * K, 1, 1)
    logits[0, (dh + K // 2) * K + (dw + K // 2)] = self.LARGE
    return logits

  # Runs a model like inference does, with the features that its network predicts replaced by logits
  # which leave the image as it is: the kernels take their center tap, nothing is blended with the
  # coarser levels, and the history has no weight. finest replaces the logits of the named features
  # of the finest level. Without a history the frame is the first one.
  def run_model_with_features(self, kpunet, input, history=None, output_size=None, finest={}):
    logits = {'filter': self.get_tap(kpunet.filter_kernel_size), 'upsample': 0., 'blend': -self.LARGE}
    if kpunet.temporal:
      logits.update({'hidden': 0., 'hidden_blend': -self.LARGE,
                     'resample': self.get_tap(kpunet.resample_kernel_size),
                     'hist_blend': -self.LARGE, 'hist_gate': self.LARGE})

    def set_features(module, args, features):
      features = [torch.zeros_like(f) for f in features]
      for level, f in enumerate(features):
        for name, channels in kpunet.fch.items():
          if channels.stop <= f.shape[1]:
            f[:, channels] = finest.get(name, logits[name]) if level == 0 else logits[name]
      return features

    hook = kpunet.feature_extract.register_forward_hook(set_features)
    with torch.no_grad():
      if kpunet.temporal and history is None:
        history = kpunet.get_initial_history(input, output_size)
      result = kpunet(input, history, output_size=output_size,
                      padded_output_size=self.get_padded_size(kpunet, input, output_size))
    hook.remove()
    return result

  def test_model_keeps_dilated_depth(self):
    history = None
    for _ in range(2):
      input = self.get_input(64, 64)
      _, history, _ = self.run_model(input, history)
      depth = input['z']
      self.assertTrue(torch.equal(history['dilated_depth'], dilate(depth, mode='min')))
      self.assertFalse(torch.equal(history['dilated_depth'], depth))

  def test_output_and_history_have_the_size_of_the_image(self):
    H, W = 40, 72 # the output is not a multiple of the alignment of the network at any factor
    for upscale in [1, 2, 3]:
      with self.subTest(upscale=upscale):
        OH, OW = H * upscale, W * upscale
        history = None
        for _ in range(2):
          output, history, network_input = self.run_model(self.get_input(H, W), history, (OH, OW))
          self.assertEqual(tuple(network_input.shape[-2:]), self.kpunet.get_padded_size((OH, OW)))
          self.assertEqual(tuple(output['col'].shape[-2:]), (OH, OW))
          self.assertEqual(tuple(history['output'].shape[-2:]), (OH, OW))
          self.assertEqual(tuple(history['hidden'].shape[-2:]), (OH, OW))
          self.assertEqual(tuple(history['dilated_depth'].shape[-2:]), (H, W))
          self.assertTrue(torch.isfinite(output['col']).all())

  def test_padded_size(self):
    self.assertEqual(self.kpunet.get_padded_size((64, 96)), (64, 96))
    self.assertEqual(self.kpunet.get_padded_size((65, 97)), (96, 128))
    self.assertEqual(self.kpunet.get_padded_size((1080, 1920)), (1088, 1920))
    self.assertEqual(self.kpunet.get_padded_size((8, 8)), (32, 64)) # 2 pixels wide at the coarsest level

  def test_model_pads_only_to_the_specified_size(self):
    # Without a padded size, the network gets an image that it cannot process as it is
    input = self.get_input(40, 72)
    history = self.kpunet.get_initial_history(input)
    with self.assertRaises(RuntimeError), torch.no_grad():
      self.kpunet(input, history)

    input = self.get_input(64, 128)
    network_sizes = []
    hook = self.kpunet.feature_extract.register_forward_pre_hook(
      lambda module, args: network_sizes.append(tuple(args[0].shape[-2:])))
    with torch.no_grad():
      for padded_output_size in [None, (64, 128), (96, 192)]:
        output, _ = self.kpunet(input, self.kpunet.get_initial_history(input),
                                padded_output_size=padded_output_size)
        self.assertEqual(tuple(output['col'].shape[-2:]), (64, 128))
    hook.remove()
    self.assertEqual(network_sizes, [(64, 128), (64, 128), (96, 192)])

  def test_samples_the_input_at_the_ratio_of_the_images_up_to_its_edges(self):
    # The network gets the nearest input pixel of each output pixel, clamped to the image, and zero
    # outside the image. The padded sizes are not at the ratio of the images (3x: the output of
    # 120 x 216 is padded to 128 x 224), and with a jitter the last pixels are past the input.
    for (H, W), (OH, OW) in [((40, 72), (40, 72)), ((40, 72), (80, 144)), ((40, 72), (120, 216)),
                             ((43, 75), (64, 112))]:
      for jitter in [(0., 0.), (0.4, -0.3), (-0.4, 0.3)]:
        with self.subTest(size=(H, W), output_size=(OH, OW), jitter=jitter):
          _, _, network_input = self.run_model(self.get_input(H, W, jitter), None, (OH, OW))
          self.assertTrue(torch.equal(network_input[0, 0, :OH, 0], self.get_source(H, OH, jitter[1])))
          self.assertTrue(torch.equal(network_input[0, 1, 0, :OW], self.get_source(W, OW, jitter[0])))
          # No input outside the image, where the channels of the image are zero
          self.assertTrue(torch.all(network_input[:, :, OH:] == 0.))
          self.assertTrue(torch.all(network_input[:, :, :, OW:] == 0.))

  def test_network_gets_the_depth_slope_of_the_input(self):
    # The channel after the color and the disocclusion mask is the slope of the depth at the nearest
    # input pixel of each output pixel, with and without a previous frame
    self.assertEqual(self.kpunet.in_channels, 16)
    for (H, W), (OH, OW) in [((40, 72), (40, 72)), ((40, 72), (80, 144)), ((40, 72), (120, 216))]:
      with self.subTest(size=(H, W), output_size=(OH, OW)):
        history = None
        for _ in range(2):
          input = self.get_input(H, W)
          _, history, network_input = self.run_model(input, history, (OH, OW))
          slope = get_depth_slope(input['z'], dilate(input['z'], mode='min'))[0, 0]
          self.assertTrue(0. < slope.mean().item() < 1.)
          rows    = (self.get_source(H, OH) - 1.).long()
          columns = (self.get_source(W, OW) - 1.).long()
          self.assertEqual(network_input.shape[1], self.kpunet.in_channels)
          self.assertTrue(torch.equal(network_input[0, 4, :OH, :OW], slope[rows][:, columns]))

  def test_network_gets_the_depth_slope_of_a_padded_input(self):
    # The input tiles of training are the top left of a zero-padded tensor of the size of the output,
    # whose size is passed along, and they are jittered: the slope is that of the image alone
    jitter = (0.4, -0.3)
    for (H, W), (OH, OW) in [((64, 128), (64, 128)), ((32, 64), (64, 128)), ((32, 64), (96, 192))]:
      with self.subTest(size=(H, W), output_size=(OH, OW)):
        image = self.get_input(H, W, jitter)
        input = {aov: F.pad(image[aov], (0, OW - W, 0, OH - H)) for aov in ['col', 'z', 'mvzb']}
        input['jitter_offset'] = image['jitter_offset']
        network_input = []
        hook = self.kpunet.feature_extract.register_forward_pre_hook(
          lambda module, args: network_input.append(args[0]))
        with torch.no_grad():
          history = self.kpunet.get_initial_history(input)
          for _ in range(2):
            _, history = self.kpunet(input, history, torch.tensor([[H, W]]))
        hook.remove()
        slope   = get_depth_slope(image['z'], dilate(image['z'], mode='min'))[0, 0]
        rows    = (self.get_source(H, OH, jitter[1]) - 1.).long()
        columns = (self.get_source(W, OW, jitter[0]) - 1.).long()
        for frame in network_input:
          self.assertTrue(torch.equal(frame[0, 4], slope[rows][:, columns]))

  def test_spatial_network_gets_the_depth_slope_of_the_input(self):
    # The channel after the color and the auxiliary AOVs is the slope of the depth, which is zero in the
    # padding. Without the depth AOV, or with the depth as the main AOV, the network has no such channel.
    kpunet = model.KPUNet({'col', 'alb', 'z'}, lambda x: x).eval()
    self.assertEqual(kpunet.in_channels, 7)
    self.assertEqual(model.KPUNet({'col', 'alb'}, lambda x: x).in_channels, 6)
    self.assertEqual(model.KPUNet({'z'}, lambda x: x).in_channels, 1)
    H, W = 40, 72
    input = self.get_input(H, W)
    input = {'col': input['col'], 'alb': torch.rand(1, 3, H, W), 'z': input['z']}
    network_input = []
    hook = kpunet.feature_extract.register_forward_pre_hook(
      lambda module, args: network_input.append(args[0]))
    with torch.no_grad():
      kpunet(input, padded_output_size=self.get_padded_size(kpunet, input))
    hook.remove()
    network_input, = network_input
    slope = get_depth_slope(input['z'], dilate(input['z'], mode='min'))
    self.assertTrue(0. < slope.mean().item() < 1.)
    self.assertEqual(network_input.shape[1], kpunet.in_channels)
    self.assertTrue(torch.equal(network_input[:, :3, :H, :W], input['col']))
    self.assertTrue(torch.equal(network_input[:, 3:6, :H, :W], input['alb']))
    self.assertTrue(torch.equal(network_input[:, 6:, :H, :W], slope))
    self.assertTrue(torch.all(network_input[:, :, H:] == 0.))
    self.assertTrue(torch.all(network_input[:, :, :, W:] == 0.))

  def test_disocclusion_mask_has_a_fixed_threshold(self):
    # The mask of the network, the channel after the color, is valid where the depth has changed by a
    # smaller fraction than the depth separation threshold since the previous frame. The threshold is
    # a constant: the model does not learn it.
    self.assertFalse(any('threshold' in name for name in self.kpunet.state_dict()))
    for change, valid in [(0.96, 1.), (1.04, 0.), (-0.96, 1.), (-1.04, 0.)]:
      with self.subTest(change=change):
        input = self.get_input(40, 72)
        input['z'] = torch.full_like(input['z'], 4.)
        _, history, network_input = self.run_model(input)
        self.assertTrue(torch.all(network_input[0, 3, :40, :72] == 0.)) # no history yet
        input['z'] = torch.full_like(input['z'], 4. * (1. + change * DISOCCLUSION_THRESHOLD))
        _, _, network_input = self.run_model(input, history)
        self.assertTrue(torch.all(network_input[0, 3, :40, :72] == valid))

  def test_first_frame_has_no_valid_history(self):
    # The mask of the network, the channel after the color, is zero in the first frame, which has no
    # previous frame, also where the depth is zero like that of its initial history
    input = self.get_input(40, 72)
    input['z'][..., :20, :] = 0.
    _, _, network_input = self.run_model(input)
    self.assertTrue(torch.all(network_input[0, 3] == 0.))

  def test_padding_is_at_the_bottom_and_the_right(self):
    # The features differ in the padding, where the kernels take the pixel below and to the right, the
    # history has no weight and the hidden state is another: none of it shows in the output and the
    # history, with and without a previous frame
    H, W = 40, 72
    PH, PW = self.kpunet.get_padded_size((H, W))
    image = torch.zeros(1, 1, PH, PW, dtype=torch.bool)
    image[..., :H, :W] = True
    tap = torch.where(image, self.get_tap(3), self.get_tap(3, 1, 1))
    history_logits = torch.where(image, self.LARGE, -self.LARGE)
    hidden_logits = torch.rand(1, self.kpunet.hidden_channels, PH, PW)
    finest = {'filter': tap, 'resample': tap, 'hidden': hidden_logits, 'hist_blend': history_logits,
              'hist_gate': history_logits}

    input = self.get_input(H, W)
    color = input['col']
    output, history = self.run_model_with_features(self.kpunet, input, finest=finest)
    self.assertTrue(torch.equal(output['col'], color))
    self.assertTrue(torch.equal(history['output'], color))
    self.assertTrue(torch.equal(history['hidden'], torch.sigmoid(hidden_logits[..., :H, :W])))

    # The previous output is zero, and has all the weight that the model accumulates history with
    history['output'] = torch.zeros_like(color)
    output, history = self.run_model_with_features(self.kpunet, input, history, finest=finest)
    self.assertTrue(torch.equal(output['col'], color + self.kpunet.accum_scale * (0. - color)))
    self.assertTrue(torch.equal(history['hidden'], torch.sigmoid(hidden_logits[..., :H, :W])))

  def test_history_is_zero_outside_the_image(self):
    # The pixels were 2 rows further down in the previous frame, whose output has all the weight that
    # the model accumulates history with: the last 2 rows of the image have no history
    H, W = 40, 72
    finest = {'hist_blend': self.LARGE}
    input = self.get_input(H, W)
    color = input['col']
    _, history = self.run_model_with_features(self.kpunet, input, finest=finest)
    history['output'] = torch.ones_like(color)
    input['mvzb'][:, 1] = 2.
    output, _ = self.run_model_with_features(self.kpunet, input, history, finest=finest)
    prev_output = torch.ones_like(color)
    prev_output[..., H - 2:, :] = 0.
    self.assertTrue(torch.equal(output['col'], color + self.kpunet.accum_scale * (prev_output - color)))

  # Returns an image with every pixel replaced by the one below and to the right of it, or by the
  # nearest one at the edge
  def get_shifted(self, image):
    return F.pad(image, (0, 1, 0, 1), mode='replicate')[..., 1:, 1:]

  def test_temporal_model_pads_the_image_with_its_nearest_pixels(self):
    # The filter takes the pixel below and to the right, which at the edge of the output is in the
    # padding: it is the nearest pixel of the output, as resampled and blended with the history
    finest = {'filter': self.get_tap(3, 1, 1), 'hist_blend': 0.}
    for (H, W), (OH, OW) in [((40, 72), (40, 72)), ((40, 72), (120, 216))]:
      with self.subTest(size=(H, W), output_size=(OH, OW)):
        input = self.get_input(H, W)
        color = torch.stack((self.get_source(H, OH).view(OH, 1).expand(OH, OW),
                             self.get_source(W, OW).view(1, OW).expand(OH, OW),
                             torch.zeros(OH, OW))).unsqueeze(0) # resampled
        output, history = self.run_model_with_features(self.kpunet, input, None, (OH, OW), finest)
        self.assertTrue(torch.equal(output['col'], self.get_shifted(color)))

        # The previous output has half of the weight that the model accumulates history with
        history['output'] = torch.full_like(color, 3.)
        output, _ = self.run_model_with_features(self.kpunet, input, history, (OH, OW), finest)
        weight = 0.5 * self.kpunet.accum_scale
        self.assertTrue(torch.equal(output['col'], self.get_shifted(color + weight * (3. - color))))

  def test_spatial_model_pads_the_image_with_its_nearest_pixels(self):
    kpunet = model.KPUNet({'col'}, lambda x: x).eval()
    input = {'col': self.get_input(40, 72)['col']}
    tap = self.get_tap(kpunet.filter_kernel_size, 1, 1) # the pixel below and to the right
    output = self.run_model_with_features(kpunet, input, finest={'filter': tap})
    self.assertTrue(torch.equal(output['col'], self.get_shifted(input['col'])))

  def test_inference_passes_images_as_they_are(self):
    call = {}

    class Model:
      get_padded_size = self.kpunet.get_padded_size

      def get_initial_history(self, input, output_size):
        return {}

      def __call__(self, input, history, output_size, padded_output_size, exposure):
        call.update(input_size=tuple(input['col'].shape[-2:]), output_size=output_size,
                    padded_output_size=padded_output_size)
        return {'col': torch.ones(1, 3, *output_size)}, {}

    inference = infer.Infer.__new__(infer.Infer)
    inference.result_cfg = SimpleNamespace(precision='fp32')
    inference.device = torch.device('cpu')
    inference.aovs = {'col', 'z'}
    inference.main_aov = 'col'
    inference.temporal = True
    inference.missing_aovs = set()
    inference.aux_infers = {}
    inference.model = Model()
    cases = [(1., (40, 72), (64, 96)), (3., (120, 216), (128, 224)), (1.5, (60, 108), (64, 128)),
             (1.7, (68, 122), (96, 128))]
    for upscale, output_size, padded_output_size in cases:
      with self.subTest(upscale=upscale):
        inference.upscale = upscale
        output, _ = inference({'col': torch.ones(1, 3, 40, 72), 'z': torch.ones(1, 1, 40, 72)})
        self.assertEqual(call, {'input_size': (40, 72), 'output_size': output_size,
                                'padded_output_size': padded_output_size})
        self.assertEqual(tuple(output.shape[-2:]), output_size)

if __name__ == '__main__':
  unittest.main()
