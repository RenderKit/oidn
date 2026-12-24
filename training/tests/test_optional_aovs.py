## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import io
import itertools
import os
import sys
import tempfile
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
import dataset
import infer
import preprocess
import tza
from config import save_config
from image import save_image
from util import save_json


class OptionalAOVConfigTests(unittest.TestCase):
  def test_auxiliary_aovs_can_be_optional_except_the_depth_of_a_temporal_model(self):
    aovs = {'col', 'alb', 'dalb', 'salb', 'nrm', 'rgh', 'z', 'mvzb', 'mvf', 'docb', 'docf'}
    auxiliary_aovs = {'alb', 'dalb', 'salb', 'nrm', 'rgh', 'z'}
    self.assertEqual(config.get_optional_aovs(aovs, temporal=False), auxiliary_aovs)
    self.assertEqual(config.get_optional_aovs(aovs, temporal=True), auxiliary_aovs - {'z'})
    self.assertEqual(config.get_optional_aovs({'alb'}, temporal=False), set()) # not the main AOV
    # All of them have values for where they are missing
    self.assertEqual(set(dataset.MISSING_AOV_VALUES), auxiliary_aovs)

  def test_diffuse_and_specular_albedos_are_a_group(self):
    # Images have both or neither of them, every other AOV is a group by itself
    optional_aovs = {'salb', 'rgh', 'dalb', 'alb', 'nrm', 'z'}
    self.assertEqual(config.get_optional_aov_groups(optional_aovs),
                     [['dalb', 'salb'], ['alb'], ['nrm'], ['rgh'], ['z']])
    self.assertEqual(config.get_optional_aov_groups({'salb', 'nrm'}), [['salb'], ['nrm']])
    self.assertEqual(config.get_optional_aov_groups(set()), [])
    # AOVs with only one of them have a part of their group
    for aovs, partial_groups in [({'dalb'}, [['dalb', 'salb']]), ({'salb', 'nrm', 'z'}, [['dalb', 'salb']]),
                                 ({'dalb', 'salb'}, []), ({'dalb', 'salb', 'rgh'}, []), ({'nrm'}, []),
                                 (set(), [])]:
      with self.subTest(aovs=aovs):
        self.assertEqual(config.get_partial_aov_groups(optional_aovs, aovs), partial_groups)

  # Parses the command line of a training run with the specified AOVs and options
  def parse_args(self, aovs, options):
    arguments = ['train.py', '--aovs'] + aovs + ['--data', 'unused', '--filter', 'RT', '--device', 'cpu',
                                                 '--compile', 'off'] + options
    with patch.object(sys, 'argv', arguments), redirect_stdout(io.StringIO()), \
         redirect_stderr(io.StringIO()):
      return config.parse_args('train')

  def test_command_line(self):
    spatial_aovs  = ['col', 'alb', 'nrm', 'z']
    temporal_aovs = ['col', 'dalb', 'salb', 'nrm', 'rgh', 'z', 'mvzb', 'docb']
    temporal      = ['--num_timesteps', '2']

    # No AOV is optional by default
    cfg = self.parse_args(spatial_aovs, [])
    self.assertEqual((cfg.optional_aovs, cfg.optional_aov_prob), (set(), 0.1))
    cfg = self.parse_args(spatial_aovs, ['--optional_aovs', 'alb', 'z', '--optional_aov_prob', '0.25'])
    self.assertEqual((cfg.optional_aovs, cfg.optional_aov_prob), ({'alb', 'z'}, 0.25))
    cfg = self.parse_args(temporal_aovs, temporal + ['--optional_aovs', 'dalb', 'salb', 'nrm', 'rgh'])
    self.assertEqual(cfg.optional_aovs, {'dalb', 'salb', 'nrm', 'rgh'})
    cfg = self.parse_args(temporal_aovs, temporal + ['--optional_aovs', 'rgh', 'nrm'])
    self.assertEqual(cfg.optional_aovs, {'nrm', 'rgh'})

    # The main AOV, an AOV that the model does not have, the depth and the motion vectors of a temporal
    # model and the AOVs of the loss cannot be optional, the diffuse and specular albedos only together,
    # and the probability must be one
    for aovs, options in [(spatial_aovs,  ['--optional_aovs', 'col']),
                          (spatial_aovs,  ['--optional_aovs', 'alb', 'rgh']),
                          (temporal_aovs, temporal + ['--optional_aovs', 'z']),
                          (temporal_aovs, temporal + ['--optional_aovs', 'mvzb']),
                          (temporal_aovs, temporal + ['--optional_aovs', 'docb']),
                          (temporal_aovs, temporal + ['--optional_aovs', 'dalb', 'nrm']),
                          (temporal_aovs, temporal + ['--optional_aovs', 'salb']),
                          (spatial_aovs,  ['--optional_aovs', 'alb', '--optional_aov_prob', '-0.1']),
                          (spatial_aovs,  ['--optional_aovs', 'alb', '--optional_aov_prob', '1.5']),
                          (spatial_aovs,  ['--optional_aovs', 'alb', '--optional_aov_prob', 'nan'])]:
      with self.subTest(options=options), self.assertRaises(SystemExit):
        self.parse_args(aovs, options)


class AOVArgumentTests(unittest.TestCase):
  # Parses the command line of a script
  def parse_args(self, cmd, arguments):
    with patch.object(sys, 'argv', [cmd + '.py'] + arguments), redirect_stdout(io.StringIO()), \
         redirect_stderr(io.StringIO()):
      return config.parse_args(cmd)

  def test_preprocessing_and_training_require_the_aovs(self):
    options = ['--data', 'unused', '--device', 'cpu']
    for cmd in ['preprocess', 'train']:
      # The AOVs are a named list, which can follow other lists
      for name in ['--aovs', '-a']:
        with self.subTest(cmd=cmd, name=name):
          cfg = self.parse_args(cmd, options + ['--aux_results', 'prefilter', name, 'col', 'alb', 'nrm'])
          self.assertEqual((cfg.aovs, cfg.aux_results), ({'col', 'alb', 'nrm'}, ['prefilter']))
      # No AOVs, an empty list, AOVs without the name of the argument, an unknown AOV and prefilter
      # results with a short name, which they do not have
      for arguments in [options, options + ['--aovs'], ['col', 'alb'] + options,
                        options + ['--aovs', 'col', 'xyz'], options + ['--aovs', 'col', '-ar', 'prefilter']]:
        with self.subTest(cmd=cmd, arguments=arguments), self.assertRaises(SystemExit):
          self.parse_args(cmd, arguments)

  def test_diffuse_and_specular_albedos_are_auxiliary_aovs_together(self):
    options = ['--data', 'unused', '--device', 'cpu']
    for cmd in ['preprocess', 'train']:
      # One of them alone is the main AOV, of a prefilter
      for aovs in [['col', 'salb', 'nrm', 'dalb'], ['col', 'nrm'], ['dalb'], ['salb']]:
        with self.subTest(cmd=cmd, aovs=aovs):
          self.assertEqual(self.parse_args(cmd, options + ['--aovs'] + aovs).aovs, set(aovs))
      for aovs in [['col', 'dalb', 'nrm'], ['col', 'salb'], ['sh1', 'salb', 'nrm']]:
        with self.subTest(cmd=cmd, aovs=aovs), self.assertRaises(SystemExit):
          self.parse_args(cmd, options + ['--aovs'] + aovs)

  def test_inference_takes_the_aovs_of_the_images(self):
    options = ['--result', 'unused', '--data', 'unused', '--device', 'cpu']
    self.assertIsNone(self.parse_args('infer', options).aovs)
    for name in ['--aovs', '-a']:
      with self.subTest(name=name):
        cfg = self.parse_args('infer', options + ['--aux_results', 'prefilter', name, 'col', 'nrm'])
        self.assertEqual((cfg.aovs, cfg.aux_results), (['col', 'nrm'], ['prefilter']))
    # An empty list, AOVs without the name of the argument and the removed list of missing AOVs
    for arguments in [options + ['--aovs'], ['col', 'nrm'] + options, options + ['--missing_aovs', 'alb']]:
      with self.subTest(arguments=arguments), self.assertRaises(SystemExit):
        self.parse_args('infer', arguments)


class MissingAOVTests(unittest.TestCase):
  def test_missing_aovs_have_the_values_of_the_background(self):
    # Images of a background as the renderer of the training datasets saves it
    background = {'col': torch.rand(3, 2, 2), 'alb': torch.zeros(3, 2, 2), 'dalb': torch.zeros(3, 2, 2),
                  'salb': torch.full((3, 2, 2), 0.5), 'nrm': torch.zeros(3, 2, 2),
                  'rgh': torch.zeros(1, 2, 2), 'z': torch.full((1, 2, 2), float('inf'))}
    aovs = set(background)
    with tempfile.TemporaryDirectory() as dir:
      name = dataset.join_image_name(dir, 'image%s')
      for aov, image in background.items():
        save_image(name % ('.' + aov) + '.exr', image)
      image, _ = dataset.load_image_aovs(name, aovs)
    for aov, indices in dataset.get_channel_indices_by_aov(aovs - {'col'}, aovs).items():
      with self.subTest(aov=aov):
        missing = dataset.get_missing_aov_image(aov, image[:3])
        self.assertEqual(missing.dtype, image.dtype)
        self.assertTrue(torch.equal(missing, image[indices]))

  def test_missing_aov_images_are_like_the_specified_image(self):
    # A sequence of images (DCHW) as a preprocessed dataset stores them
    for aov, channels, dtype in [('dalb', 3, torch.float16), ('rgh', 1, torch.float16),
                                 ('z', 1, torch.float32)]:
      with self.subTest(aov=aov):
        missing = dataset.get_missing_aov_image(aov, torch.zeros(5, channels, 4, 6, dtype=dtype))
        self.assertEqual((tuple(missing.shape), missing.dtype), ((5, channels, 4, 6), dtype))
        self.assertTrue(torch.all(missing == dataset.MISSING_AOV_VALUES[aov]))


class TrainingDatasetTests(unittest.TestCase):
  spatial_aovs  = {'col', 'alb', 'nrm', 'z'}
  temporal_aovs = {'col', 'dalb', 'salb', 'nrm', 'rgh', 'z', 'mvzb', 'docb'}

  def setUp(self):
    # The archive reader of a dataset keeps its file open
    warnings.filterwarnings('ignore', message=r'unclosed file .*images\.tza', category=ResourceWarning)

  # Preprocesses a sequence of 4x4 images with the specified AOVs into a dataset in a directory, and
  # returns the configuration for training with it. No AOV has the value of a missing one in any pixel.
  def preprocess_dataset(self, dir, aovs, num_frames=1, clean_aux=False):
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
        for aov in sorted(aovs & {'col', 'alb', 'dalb', 'salb', 'nrm'}):
          save_image(name % ('.' + aov) + '.exr', torch.rand(3, 4, 4) * 0.3 + 0.1)
        if 'rgh' in aovs:
          save_image(name % '.rgh' + '.exr', torch.rand(1, 4, 4) * 0.3 + 0.1)
        save_image(name % '.z' + '.exr', torch.rand(1, 4, 4) * 100. + 0.1)
        if 'mvzb' in aovs:
          save_image(name % '.mvb' + '.exr', torch.rand(3, 4, 4) - 0.5)
        if 'docb' in aovs and prefix == 'ref':
          save_image(name % '.docb' + '.exr', torch.rand(1, 4, 4))
    data_dir = os.path.join(cfg.preproc_dir, 'data.0')
    os.makedirs(data_dir)
    with tza.Writer(os.path.join(data_dir, 'images.tza')) as output_tza:
      samples, metadata = preprocess.preprocess_sample_group(
        torch.device('cpu'), cfg, dir, output_tza, [names['in']], names['ref'], [0], None)
    save_json(os.path.join(data_dir, 'samples.json'), samples)
    save_json(os.path.join(data_dir, 'metadata.json'), metadata)
    save_config(data_dir, cfg)
    return cfg

  # Returns a training dataset with the specified optional AOVs
  def get_dataset(self, cfg, optional_aovs, prob):
    return dataset.TrainingDataset(SimpleNamespace(**dict(vars(cfg), optional_aovs=optional_aovs,
                                                          optional_aov_prob=prob)), 'data')

  # Returns the AOVs of an input record that are missing: in the whole sequence or not at all
  def get_missing_aovs(self, record):
    missing_aovs = set()
    for aov in set(record) & set(dataset.MISSING_AOV_VALUES):
      is_missing = record[aov] == dataset.get_missing_aov_image(aov, record[aov])
      self.assertEqual(is_missing.all().item(), is_missing.any().item())
      if is_missing.all():
        missing_aovs.add(aov)
    return missing_aovs

  def test_samples_miss_every_combination_of_the_optional_aovs(self):
    # The diffuse and specular albedos are missing only together
    for aovs, groups, num_frames in [(self.spatial_aovs,  [{'alb'}, {'nrm'}, {'z'}], 1),
                                     (self.spatial_aovs,  [{'nrm'}], 1),
                                     (self.temporal_aovs, [{'dalb', 'salb'}, {'nrm'}, {'rgh'}], 3),
                                     (self.temporal_aovs, [{'dalb', 'salb'}], 3)]:
      optional_aovs = set().union(*groups)
      with self.subTest(optional_aovs=optional_aovs), tempfile.TemporaryDirectory() as dir:
        cfg = self.preprocess_dataset(dir, aovs, num_frames)
        data = self.get_dataset(cfg, optional_aovs, 1.)
        torch.manual_seed(1)
        subsets = set()
        for _ in range(300):
          sample = data[0]
          self.assertEqual(set(sample['input']) - {'exposure'}, dataset.get_input_aovs(aovs))
          for aov, image in sample['input'].items():
            if aov != 'exposure':
              self.assertEqual(image.shape[0], num_frames)
          subsets.add(frozenset(self.get_missing_aovs(sample['input'])))
        # Every subset of the groups but the empty one
        expected = {frozenset().union(*subset) for count in range(1, len(groups) + 1)
                    for subset in itertools.combinations(groups, count)}
        self.assertEqual(subsets, expected)

  def test_a_share_of_the_samples_misses_optional_aovs(self):
    with tempfile.TemporaryDirectory() as dir:
      cfg = self.preprocess_dataset(dir, self.temporal_aovs, num_frames=2)
      optional_aovs = {'dalb', 'salb', 'nrm', 'rgh'}
      # Without optional AOVs or with a probability of zero no sample misses any
      for optional_aovs, prob, min_count, max_count in [(set(), 1., 0, 0), (optional_aovs, 0., 0, 0),
                                                        (optional_aovs, 0.25, 400, 600)]:
        with self.subTest(optional_aovs=optional_aovs, prob=prob):
          data = self.get_dataset(cfg, optional_aovs, prob)
          torch.manual_seed(1)
          count = sum(bool(self.get_missing_aovs(data[0]['input'])) for _ in range(2000))
          self.assertTrue(min_count <= count <= max_count, count)

  def test_clean_auxiliary_aovs_can_be_missing(self):
    with tempfile.TemporaryDirectory() as dir:
      cfg = self.preprocess_dataset(dir, self.spatial_aovs, clean_aux=True)
      data = self.get_dataset(cfg, {'alb', 'nrm'}, 1.)
      torch.manual_seed(1)
      for _ in range(16):
        sample = data[0]
        missing_aovs = self.get_missing_aovs(sample['input'])
        self.assertTrue(missing_aovs and missing_aovs <= {'alb', 'nrm'})
        self.assertEqual(set(sample['target']), {'col'})


class InferenceTests(unittest.TestCase):
  # Returns the inference function of a result with the specified configuration, with a model that does
  # nothing, for input images with the specified AOVs
  def get_inference(self, dir, image_aovs, is_aux=False, **result_cfg):
    cfg = SimpleNamespace(results_dir=dir, result='result', upscale=1., compile=None, num_epochs=None,
                          aux_results=[], aovs=image_aovs)
    result_cfg = SimpleNamespace(**dict(dict(aovs={'col', 'alb', 'nrm', 'z'}, num_timesteps=1,
                                             precision='fp32'), **result_cfg))
    os.makedirs(os.path.join(dir, 'result'), exist_ok=True)
    with patch.object(infer, 'load_config', return_value=result_cfg), \
         patch.object(infer, 'get_model', return_value=MagicMock()), \
         patch.object(infer, 'load_checkpoint', return_value={'epoch': 1}), \
         redirect_stdout(io.StringIO()):
      return infer.Infer(cfg, torch.device('cpu'), is_aux=is_aux)

  def test_only_the_aovs_of_the_images_are_loaded(self):
    with tempfile.TemporaryDirectory() as dir:
      # The images have all input AOVs of the result by default
      inference = self.get_inference(dir, None, optional_aovs={'alb', 'z'})
      self.assertEqual((inference.aovs, inference.missing_aovs), ({'col', 'alb', 'nrm', 'z'}, set()))
      inference = self.get_inference(dir, ['nrm', 'col'], optional_aovs={'alb', 'z'})
      self.assertEqual((inference.aovs, inference.missing_aovs), ({'col', 'nrm'}, {'alb', 'z'}))
      inference = self.get_inference(dir, ['z', 'col', 'alb', 'nrm'])
      self.assertEqual((inference.aovs, inference.missing_aovs), ({'col', 'alb', 'nrm', 'z'}, set()))

  def test_images_have_only_input_aovs_of_the_result(self):
    # The disocclusion mask is an AOV of the target images only
    result_cfg = dict(aovs={'col', 'nrm', 'z', 'mvzb', 'docb'}, num_timesteps=2, optional_aovs={'nrm'})
    with tempfile.TemporaryDirectory() as dir:
      inference = self.get_inference(dir, ['col', 'z', 'mvzb'], **result_cfg)
      self.assertEqual((inference.aovs, inference.missing_aovs), ({'col', 'z', 'mvzb'}, {'nrm'}))
      for image_aovs in [['col', 'nrm', 'z', 'mvzb', 'docb'], ['col', 'nrm', 'z', 'mvzb', 'rgh']]:
        with self.subTest(image_aovs=image_aovs), self.assertRaises(SystemExit):
          self.get_inference(dir, image_aovs, **result_cfg)

  def test_only_optional_aovs_of_the_result_can_be_missing(self):
    with tempfile.TemporaryDirectory() as dir:
      # The main AOV is not optional, and a result trained without optional AOVs has none
      for image_aovs, result_cfg in [(['col', 'alb', 'z'], dict(optional_aovs={'alb', 'z'})),
                                     (['col', 'z'], dict(optional_aovs={'alb', 'z'})),
                                     (['alb', 'nrm', 'z'], dict(optional_aovs={'alb', 'z'})),
                                     (['col', 'nrm', 'z'], dict(optional_aovs=set())),
                                     (['col', 'nrm', 'z'], dict())]:
        with self.subTest(image_aovs=image_aovs, result_cfg=result_cfg), self.assertRaises(SystemExit):
          self.get_inference(dir, image_aovs, **result_cfg)

  def test_diffuse_and_specular_albedos_are_missing_together(self):
    result_cfg = dict(aovs={'col', 'dalb', 'salb', 'nrm'}, optional_aovs={'dalb', 'salb', 'nrm'})
    with tempfile.TemporaryDirectory() as dir:
      inference = self.get_inference(dir, ['nrm', 'col'], **result_cfg)
      self.assertEqual((inference.aovs, inference.missing_aovs), ({'col', 'nrm'}, {'dalb', 'salb'}))
      for image_aovs in [['col', 'salb', 'nrm'], ['col', 'dalb']]:
        with self.subTest(image_aovs=image_aovs), self.assertRaises(SystemExit):
          self.get_inference(dir, image_aovs, **result_cfg)

  def test_prefilter_takes_its_own_aov(self):
    # The specified AOVs are those of the images that the main result gets
    with tempfile.TemporaryDirectory() as dir:
      inference = self.get_inference(dir, ['col', 'nrm'], is_aux=True, aovs={'alb'})
      self.assertEqual((inference.aovs, inference.missing_aovs), ({'alb'}, set()))

  def test_model_gets_the_missing_aovs(self):
    with tempfile.TemporaryDirectory() as dir:
      inference = self.get_inference(dir, ['col', 'nrm'], optional_aovs={'alb', 'z'})
    inputs = {}

    class Model:
      def get_padded_size(self, size):
        return size

      def __call__(self, input, padded_output_size, exposure):
        inputs.update(input)
        return {'col': input['col']}

    inference.model = Model()
    color, normal = torch.rand(1, 3, 6, 8), torch.rand(1, 3, 6, 8)
    inference({'col': color, 'nrm': normal})
    self.assertEqual(set(inputs), {'col', 'alb', 'nrm', 'z'})
    self.assertTrue(torch.equal(inputs['nrm'], normal))
    for aov, channels in [('alb', 3), ('z', 1)]:
      self.assertEqual((tuple(inputs[aov].shape), inputs[aov].dtype), ((1, channels, 6, 8), torch.float32))
      self.assertTrue(torch.all(inputs[aov] == dataset.MISSING_AOV_VALUES[aov]))


if __name__ == '__main__':
  unittest.main()
