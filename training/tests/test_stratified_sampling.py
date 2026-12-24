## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dataset
import preprocess
import tza
from config import save_config
from image import save_image
from util import save_json


class InputStratumTests(unittest.TestCase):
  # Returns the names and the strata of the inputs that the listing finds among the specified images,
  # whose names end with the specified part (e.g. a frame number)
  def get_input_strata(self, names, part='', input_variant='.*'):
    with tempfile.TemporaryDirectory() as dir:
      for name in names + ['seq_ref']:
        Path(dir, name + part + '.col.exr').touch()
      (_, input_seqs, _, input_strata), = dataset.get_image_sample_groups(dir, {'col'}, {'col'},
                                                                          input_variant=input_variant)
    return [input_seq[0] % '' for input_seq in input_seqs], input_strata

  def test_variants_of_an_input_have_the_same_stratum(self):
    # Inputs named with the samples per pixel or as the input, in the order of the listing
    for names, strata in [(['seq_00001spp', 'seq_00001spp-10x', 'seq_00001spp-20x', 'seq_00016spp-10x',
                            'seq_00016spp-20x'], [0, 0, 0, 1, 1]),
                          (['seq_00001spp', 'seq_00004spp', 'seq_00016spp'], [0, 1, 2]),
                          (['seq_in-10x', 'seq_in-20x'], [0, 0])]:
      # Without and with a frame number or another part in the names
      for part in ['', '.00', '.left']:
        with self.subTest(names=names, part=part):
          self.assertEqual(self.get_input_strata(names, part), ([name + part for name in names], strata))

  def test_strata_are_numbered_among_the_selected_inputs(self):
    names = ['seq_00001spp-10x', 'seq_00004spp-20x', 'seq_00016spp-10x', 'seq_00016spp-20x']
    for variant, inputs in [('10x', [names[0], names[2]]), ('20x', [names[1], names[3]])]:
      self.assertEqual(self.get_input_strata(names, input_variant=variant), (inputs, [0, 1]))


class TrainingDatasetTests(unittest.TestCase):
  def test_variants_of_a_sample_are_a_stratum(self):
    # Two targets of 4 tiles with 3 inputs each, of which the first two are variants of each other
    with tempfile.TemporaryDirectory() as dir:
      cfg = SimpleNamespace(aovs={'col'}, main_aov='col', tile_size=8, num_timesteps=1, clean_aux=False,
                            aux_results=[], io='cached', preproc_dir=os.path.join(dir, 'preproc'),
                            preproc_version=dataset.PREPROC_VERSION, optional_aovs=set(),
                            optional_aov_prob=0.)
      cfg.input_aovs, cfg.target_aovs = preprocess.get_input_target_aovs(cfg)
      data_dir = os.path.join(cfg.preproc_dir, 'data.0')
      os.makedirs(data_dir)
      samples = []
      with tza.Writer(os.path.join(data_dir, 'images.tza')) as output_tza:
        for target in ['a', 'b']:
          names = [f'{target}_ref%s'] + [f'{target}_in{i}%s' for i in range(3)]
          for name, size in zip(names, [12, 12, 6, 12]):
            save_image(dataset.join_image_name(dir, name) % '.col' + '.exr',
                       torch.full((3, size, size), 0.18))
          samples += preprocess.preprocess_sample_group(torch.device('cpu'), cfg, dir, output_tza,
                                                        [[name] for name in names[1:]], [names[0]],
                                                        [0, 0, 1], None)[0]
      save_json(os.path.join(data_dir, 'samples.json'), samples)
      save_config(data_dir, cfg)

      data = dataset.TrainingDataset(cfg, 'data')
      strata = [[samples[index] for index in stratum] for stratum in data.strata]

    # A stratum for every tile of both targets and both strata of their inputs, with 2 or 1 samples
    self.assertEqual(sorted(len(stratum) for stratum in strata), [1] * 8 + [2] * 8)
    keys = [{(sample['target'], sample['stratum']) for sample in stratum} for stratum in strata]
    self.assertTrue(all(len(key) == 1 for key in keys))
    self.assertEqual(len(set.union(*keys)), len(strata))


class StratifiedSamplerTests(unittest.TestCase):
  # Strata of 1, 2, 3 and 6 consecutive samples, 100 of each size
  def setUp(self):
    self.strata = []
    for size in [1, 2, 3, 6] * 100:
      first = self.strata[-1][-1] + 1 if self.strata else 0
      self.strata.append(list(range(first, first + size)))

  # Returns the samples that the sampler draws in the specified epoch
  def draw(self, sampler, epoch):
    sampler.set_epoch(epoch)
    return list(sampler)

  def test_one_sample_of_each_stratum_is_drawn_per_epoch(self):
    sampler = dataset.StratifiedSampler(self.strata, RandomSampler(self.strata))
    self.assertEqual(len(sampler), len(self.strata))
    for epoch in range(1, 8):
      samples = sorted(self.draw(sampler, epoch))
      self.assertEqual(len(samples), len(self.strata))
      for sample, stratum in zip(samples, self.strata):
        self.assertIn(sample, stratum)

  def test_every_sample_is_drawn_once_per_cycle(self):
    # Every 6 epochs from the first one are a whole number of cycles for every stratum size
    sampler = dataset.StratifiedSampler(self.strata, RandomSampler(self.strata))
    for first_epoch in [1, 7]:
      samples = [sample for epoch in range(first_epoch, first_epoch + 6)
                 for sample in self.draw(sampler, epoch)]
      for stratum in self.strata:
        for sample in stratum:
          self.assertEqual(samples.count(sample), 6 // len(stratum))

  def test_the_order_is_shuffled_for_every_cycle_and_stratum(self):
    # The positions in the strata of 6 of the samples drawn in the epochs of their first two cycles
    sampler = dataset.StratifiedSampler(self.strata, SequentialSampler(self.strata))
    samples = [self.draw(sampler, epoch) for epoch in range(1, 13)]
    indices = [index for index, stratum in enumerate(self.strata) if len(stratum) == 6]
    orders = [[tuple(samples[epoch][index] - self.strata[index][0]
                     for epoch in range(first_epoch, first_epoch + 6))
               for index in indices] for first_epoch in [0, 6]]
    # Most of the 100 strata have an order of their own, which differs between the cycles
    for cycle_orders in orders:
      self.assertGreater(len(set(cycle_orders)), 80)
    self.assertGreater(sum(a != b for a, b in zip(*orders)), 90)

  def test_single_samples_are_drawn_in_the_order_of_the_sampler(self):
    strata = [[i] for i in range(100)]
    sampler = dataset.StratifiedSampler(strata, SequentialSampler(strata))
    for epoch in [1, 2]:
      self.assertEqual(self.draw(sampler, epoch), list(range(100)))

  def test_devices_draw_different_strata_but_the_same_samples_of_them(self):
    samplers = [dataset.StratifiedSampler(self.strata,
                                          DistributedSampler(self.strata, num_replicas=2, rank=rank))
                for rank in range(2)]
    # A sampler created later, like when resuming, that draws from every stratum
    reference = dataset.StratifiedSampler(self.strata, SequentialSampler(self.strata))
    orders = []
    for epoch in [1, 2]:
      samples = [self.draw(sampler, epoch) for sampler in samplers]
      self.assertEqual(sorted(samples[0] + samples[1]), sorted(self.draw(reference, epoch)))
      orders.append([self.strata.index(stratum) for sample in samples[0] for stratum in self.strata
                     if sample in stratum])
    # The strata are shuffled differently in every epoch
    self.assertNotEqual(orders[0], orders[1])


class DataLoaderTests(unittest.TestCase):
  def setUp(self):
    self.cfg = SimpleNamespace(num_devices=1, batch_size=4, num_loaders=4, device='cpu')
    self.samples = list(range(48))
    self.strata = [list(range(i, i + 3)) for i in range(0, 48, 3)]

  def test_one_variant_of_each_sample_is_loaded_per_epoch(self):
    loader, sampler = dataset.get_data_loader(0, self.cfg, self.samples, shuffle=True, strata=self.strata)
    self.assertEqual(len(loader), len(self.strata) // self.cfg.batch_size)
    epochs = []
    for epoch in range(1, 4):
      sampler.set_epoch(epoch)
      epochs.append(sorted(sample for batch in loader for sample in batch.tolist()))
      self.assertEqual([sample // 3 for sample in epochs[-1]], list(range(len(self.strata))))
    self.assertEqual(sorted(sum(epochs, [])), self.samples)

  def test_all_samples_are_loaded_without_strata(self):
    loader, sampler = dataset.get_data_loader(0, self.cfg, self.samples, shuffle=True)
    self.assertIsNone(sampler)
    self.assertEqual(sorted(sample for batch in loader for sample in batch.tolist()), self.samples)


if __name__ == '__main__':
  unittest.main()
