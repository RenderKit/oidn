## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from filtering import blend, kernel_resample_unjitter2d, kernel_upsample2d, warp
from model import KPUNet, UNetFE


class MultiscaleFilterTests(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(91)
    self.devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])

  def make_case(self, device, temporal):
    model = KPUNet({'col', 'z', 'mvzb'}, lambda x: x, num_timesteps=32 if temporal else 1).to(device).eval()
    h, w = (17, 23) if temporal else (32, 64)
    inputs = {'col': torch.rand(1, 3, h, w, device=device, requires_grad=True),
              'z': torch.full((1, 1, h, w), 4., device=device),
              'mvzb': torch.zeros(1, 3, h, w, device=device),
              'jitter_offset': torch.tensor([.25, -.125], device=device).view(1, 2, 1, 1)}
    features = [torch.randn(1, channels, 32 >> level, 64 >> level, device=device,
                             requires_grad=True)
                for level, channels in enumerate(model.feature_extract.out_channels)]
    return model, inputs, features

  @staticmethod
  def bilinear_logits(source):
    n, _, h, w = source.shape
    # Fractions alternate 3/4, 1/4 for align_corners=False, in row-major tap order.
    fh = .75 - .5 * (torch.arange(2*h, device=source.device) % 2)
    fw = .75 - .5 * (torch.arange(2*w, device=source.device) % 2)
    weights = torch.stack([(1-fh)[:, None]*(1-fw), (1-fh)[:, None]*fw,
                           fh[:, None]*(1-fw), fh[:, None]*fw])
    return weights.log()[None].expand(n, -1, -1, -1)

  @staticmethod
  def reference_upsample(source, logits):
    n, c, h, w = source.shape
    # Extract all coarse 2x2 neighborhoods, then repeat each to its four fine-grid pixels.
    taps = F.unfold(F.pad(source, [1]*4, mode='replicate'), 2)
    taps = taps.reshape(n, c, 4, h+1, w+1)
    taps = taps.repeat_interleave(2, -2).repeat_interleave(2, -1)[..., 1:-1, 1:-1]
    return (taps * logits.softmax(1)[:, None]).sum(2)

  def reference(self, model, source, features, bilinear=False):
    levels = []
    K = model.filter_kernel_size
    for level, feature in enumerate(features):
      if level:
        source = F.avg_pool2d(source, 2)
      n, c, h, w = source.shape
      taps = F.unfold(F.pad(source, [K//2]*4, mode='replicate'), K).reshape(n, c, K*K, h, w)
      levels.append((taps * feature[:, model.fch['filter']].softmax(1)[:, None]).sum(2))
    output = levels[-1]
    for level in range(len(levels)-2, -1, -1):
      coarse = F.interpolate(output, scale_factor=2, mode='bilinear', align_corners=False) if bilinear \
        else self.reference_upsample(output, features[level][:, model.fch['upsample']])
      output = blend(levels[level], coarse, features[level][:, model.fch['blend']].sigmoid())
    return output

  def test_layout(self):
    for temporal in (False, True):
      model, _, _ = self.make_case('cpu', temporal)
      self.assertEqual(model.feature_extract.out_channels,
                       [30, 14, 14, 14, 9] if temporal else [30, 30, 30, 30, 25])
      self.assertEqual(model.fch['filter'], slice(0, model.filter_kernel_size**2))
      self.assertEqual(model.fch['upsample'], slice(model.filter_kernel_size**2,
                                                   model.filter_kernel_size**2 + 4))
      self.assertNotIn('cascade_blend', model.fch)
      if temporal:
        # The output filter of the runtime reads the first 20 features of the finest level, and the
        # input pyramid those from 16: both read the history gate
        self.assertEqual(model.fch['blend'], slice(13, 14))
        self.assertEqual(model.fch['hidden'], slice(14, 18))
        self.assertEqual(model.fch['hidden_blend'], slice(18, 19))
        self.assertEqual(model.fch['hist_gate'], slice(19, 20))
        self.assertEqual(model.fch['resample'], slice(20, 29))
        self.assertEqual(model.fch['hist_blend'], slice(29, 30))

  def test_default_initialization(self):
    for temporal in (False, True):
      for quantize in (None, 8, 4):
        with self.subTest(temporal=temporal, quantize=quantize):
          torch.manual_seed(91)
          model = KPUNet({'col', 'z', 'mvzb'}, lambda x: x, num_timesteps=32 if temporal else 1,
                         quantize=quantize)
          torch.manual_seed(91)
          expected = UNetFE(model.in_channels, model.feature_extract.out_channels,
                            norm='layer' if temporal else 'batch', quantize=quantize)
          torch.testing.assert_close(model.feature_extract.state_dict(), expected.state_dict(), rtol=0, atol=0)

  def test_upsampling_matches_reference_and_gradients(self):
    for device in self.devices:
      for h, w in ((1, 1), (1, 5), (3, 1), (3, 5)):
        for c in (1, 3, 4):
          with self.subTest(device=device, shape=(c, h, w)):
            source = torch.rand(2, c, h, w, device=device, requires_grad=True)
            logits = torch.randn(2, 4, 2*h, 2*w, device=device, requires_grad=True)
            actual = kernel_upsample2d(source, logits)
            expected = self.reference_upsample(source, logits)
            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
            probe = torch.randn_like(actual)
            actual_grad = torch.autograd.grad((actual*probe).sum(), (source, logits), retain_graph=True)
            expected_grad = torch.autograd.grad((expected*probe).sum(), (source, logits))
            for a, e in zip(actual_grad, expected_grad):
              torch.testing.assert_close(a, e, rtol=2e-5, atol=2e-6)

  def test_bilinear_weights_match_fixed_upsampling(self):
    for device in self.devices:
      for h, w in ((1, 1), (1, 5), (3, 1), (3, 5)):
        with self.subTest(device=device, shape=(h, w)):
          source = torch.rand(2, 4, h, w, device=device)
          actual = kernel_upsample2d(source, self.bilinear_logits(source))
          expected = F.interpolate(source, scale_factor=2, mode='bilinear', align_corners=False)
          torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)

  def test_upsampling_rejects_wrong_shapes(self):
    source = torch.rand(2, 3, 3, 5)
    for shape in ((2, 3, 6, 10), (1, 4, 6, 10), (2, 4, 5, 10), (2, 4, 6, 9)):
      with self.subTest(shape=shape), self.assertRaises(ValueError):
        kernel_upsample2d(source, torch.rand(shape))

  def test_independent_pyramid_matches_reference_and_gradients(self):
    for device in self.devices:
      for temporal in (False, True):
        for use_history in ((False, True) if temporal else (False,)):
          with self.subTest(device=device, temporal=temporal, history=use_history):
            model, inputs, features = self.make_case(device, temporal)
            kwargs = {}
            history = None
            if temporal:
              kwargs = dict(input_size=torch.tensor([[15, 21]], device=device), output_size=(32, 64))
              if use_history:
                history = {'output': torch.rand(1, 3, 32, 64, device=device),
                           'hidden': torch.rand(1, 4, 32, 64, device=device),
                           'dilated_depth': torch.full_like(inputs['z'], 4.),
                           'jitter_offset': -inputs['jitter_offset'],
                           'exists': torch.ones((), device=device)}
              else:
                history = model.get_initial_history(inputs, (32, 64))
              inputs['mvzb'][:, 0].fill_(.25)
            with patch.object(model.feature_extract, 'forward', return_value=features):
              result = model(inputs, history, **kwargs)
            output = result[0] if temporal else result
            source = inputs['col']
            if temporal:
              expected_hidden = features[0][:, model.fch['hidden']].sigmoid()
              if use_history:
                previous_hidden = warp(history['hidden'], output['dilated_motion'], padding_mode='zeros')
                hidden_weight = features[0][:, model.fch['hidden_blend']].sigmoid() \
                                * features[0][:, model.fch['hist_gate']].sigmoid() * model.accum_scale
                expected_hidden = blend(expected_hidden, previous_hidden, hidden_weight)
              torch.testing.assert_close(result[1]['hidden'], expected_hidden, rtol=0, atol=0)
              actual_grad, = torch.autograd.grad(result[1]['hidden'].square().sum(), features[0],
                                                 retain_graph=True)
              expected_grad, = torch.autograd.grad(expected_hidden.square().sum(), features[0],
                                                   retain_graph=True)
              torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
              source = kernel_resample_unjitter2d(source, features[0][:, model.fch['resample']],
                                                 model.resample_kernel_size, inputs['jitter_offset'], **kwargs)
              if use_history:
                previous = warp(history['output'], output['dilated_motion'], padding_mode='zeros')
                weight = features[0][:, model.fch['hist_blend']].sigmoid() \
                         * features[0][:, model.fch['hist_gate']].sigmoid() * model.accum_scale
                source = blend(source, previous, weight)
              else:
                self.assertEqual(output['dilated_motion'].count_nonzero().item(), 0)
            expected = self.reference(model, source, features)
            torch.testing.assert_close(output['col'], expected, rtol=2e-6, atol=2e-6)
            probe = torch.randn_like(expected)
            args = (inputs['col'], *features)
            actual_grad = torch.autograd.grad((output['col']*probe).sum(), args, retain_graph=True)
            expected_grad = torch.autograd.grad((expected*probe).sum(), args)
            for a, e in zip(actual_grad, expected_grad):
              torch.testing.assert_close(a, e, rtol=2e-4, atol=2e-6)
            for gradient in actual_grad[1:-1]:
              self.assertTrue((gradient[:, model.fch['upsample']].abs().amax((0, 2, 3)) > 0).all())

  def test_bilinear_pyramid_matches_baseline(self):
    for device in self.devices:
      with self.subTest(device=device):
        model, inputs, features = self.make_case(device, False)
        with torch.no_grad():
          for level, feature in enumerate(features[:-1]):
            coarse = features[level+1]
            feature[:, model.fch['upsample']] = self.bilinear_logits(coarse)
        with patch.object(model.feature_extract, 'forward', return_value=features):
          actual = model(inputs)['col']
        expected = self.reference(model, inputs['col'], features, bilinear=True)
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)

  def test_coarsest_path_is_independent_of_fine_filters(self):
    for device in self.devices:
      with self.subTest(device=device):
        model, inputs, features = self.make_case(device, False)
        with torch.no_grad():
          for feature in features[:-1]:
            feature[:, model.fch['blend']].fill_(1000.)
        with patch.object(model.feature_extract, 'forward', return_value=features):
          output = model(inputs)['col']
        output.square().mean().backward()
        for feature in features[:-1]:
          self.assertEqual(feature.grad[:, model.fch['filter']].count_nonzero().item(), 0)
        self.assertGreater(features[-1].grad.abs().max().item(), 0.)

  def test_constant_preservation_and_channel_bounds(self):
    for device in self.devices:
      with self.subTest(device=device), torch.no_grad():
        model, inputs, features = self.make_case(device, False)
        constant = torch.tensor([0., .25, 8.], device=device).view(1, 3, 1, 1)
        inputs['col'] = constant.expand_as(inputs['col'])
        with patch.object(model.feature_extract, 'forward', return_value=features):
          output = model(inputs)['col']
          torch.testing.assert_close(output, inputs['col'], rtol=2e-6, atol=2e-6)
          inputs['col'] = torch.rand_like(inputs['col']) * constant
          output = model(inputs)['col']
        self.assertTrue((output >= inputs['col'].amin((-2, -1), keepdim=True) - 2e-6).all())
        self.assertTrue((output <= inputs['col'].amax((-2, -1), keepdim=True) + 2e-6).all())


if __name__ == '__main__':
  torch.set_num_threads(4)
  unittest.main()
