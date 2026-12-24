## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import loss


# Returns the mask with every pixel as valid as the least valid of its 3x3 neighbors, like the loss
# dilates the mask of the target
def min_dilate(validity):
  return -torch.nn.functional.max_pool2d(-validity, 3, stride=1, padding=1)


class LossNormalizationTests(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(73)
    self.devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])

  def test_basic_l1_value_and_gradient_unchanged(self):
    for device in self.devices:
      for C in [1, 3, 9]:
        with self.subTest(device=device, channels=C):
          output = torch.rand(2, C, 17, 19, device=device, requires_grad=True)
          target = torch.rand_like(output)
          actual = loss.L1Loss()(output, target)
          expected = torch.abs(output - target).mean()
          torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
          actual_grad = torch.autograd.grad(actual, output)[0]
          expected_grad = torch.autograd.grad(expected, output)[0]
          torch.testing.assert_close(actual_grad, expected_grad, rtol=0., atol=0.)

  def test_total_loss_uses_fixed_disocclusion_weight(self):
    for device in self.devices:
      for C in [1, 3, 9]:
        for mixed in ([False, True] if device == 'cuda' else [False]):
          with self.subTest(device=device, channels=C, mixed=mixed):
            # The history gate is closed, so the history gate loss is zero
            output = {'col': torch.rand(2, C, 17, 19, device=device, requires_grad=True),
                      'dilated_motion': torch.zeros(2, 2, 17, 19, device=device),
                      'history_gate_logit': torch.full((2, 1, 17, 19), -torch.inf, device=device)}
            previous = {'col': torch.rand_like(output['col'], requires_grad=True)}
            target = {'col': torch.rand_like(output['col'])}
            prev_target = {'col': torch.rand_like(output['col'])}
            soft = torch.rand(2, 1, 17, 19, device=device)
            sparse = torch.zeros_like(soft)
            sparse[0, 0, 8, 9] = 1.
            masks = [torch.zeros_like(soft), torch.ones_like(soft), soft, sparse, sparse * 1e-7]
            # Mature history, so the temporal terms are weighted by its validity alone
            history_age = torch.full_like(soft, 8.)
            fn = loss.SpatialTemporalLoss(loss.L1Loss(), 'col', lambda x: x, 32).to(device)
            for i, mask in enumerate(masks):
              with self.subTest(mask=i):
                valid = 1. - mask
                target['docb'] = valid
                with torch.autocast('cuda', enabled=mixed):
                  actual, parts = fn(output, target, previous, prev_target, history_age)[:2]
                  error = torch.abs(output['col'] - target['col'])
                  spatial = error.mean()
                  prev_output = loss.warp(previous['col'], output['dilated_motion'])
                  prev_reference = loss.warp(prev_target['col'], output['dilated_motion'])
                  weight = min_dilate(valid)
                  residual = ((output['col'] - prev_output) - (target['col'] - prev_reference)) * weight
                  temporal = torch.abs(residual).mean()
                  temporal_low = loss.gaussian_low_pass(residual, fn.temporal_low_window) / \
                                 loss.gaussian_low_pass(weight, fn.temporal_low_window).clamp_min(1e-6)
                  temporal_low = (loss.temporal_low_penalty(temporal_low) * weight).mean()
                  mask = 1. - weight
                  disocclusion = (torch.abs(output['col'] - target['col']) * mask).sum() / (mask.sum() + 1e-7)
                  reference = spatial + temporal * 2. + temporal_low * 32. + disocclusion * (3. / C)
                torch.testing.assert_close(actual, reference, rtol=0., atol=0.)
                torch.testing.assert_close(parts['disocclusion'], disocclusion.detach() / C,
                                           rtol=1e-6, atol=0.)
                if i == 1:
                  torch.testing.assert_close(parts['disocclusion'], spatial.detach(), rtol=1e-6, atol=0.)
                inputs = (output['col'], previous['col'])
                actual_grad = torch.autograd.grad(actual, inputs)
                expected_grad = torch.autograd.grad(reference, inputs)
                # The CUDA convolution backward pass of the low-band filter is not bit-reproducible.
                rtol, atol = (1e-6, 1e-7) if device == 'cuda' else (0., 0.)
                for actual_value, expected_value in zip(actual_grad, expected_grad):
                  torch.testing.assert_close(actual_value, expected_value, rtol=rtol, atol=atol)
                first, first_parts = fn(output, target, None, None, None)[:2]
                torch.testing.assert_close(first, spatial, rtol=0., atol=0.)
                self.assertEqual(set(first_parts), {'spatial'})

  def test_pixels_from_outside_the_tile_are_disoccluded(self):
    # Half of every pixel is disoccluded in the mask of the target. With the motion, the nearest pixels
    # of the first columns and of the last rows in the previous frame are outside the tile: those are
    # disoccluded entirely, and only those, as the dilation of the mask does not include them.
    C, H, W = 3, 17, 19
    for device in self.devices:
      for motion, columns, rows in [((-3., 2.), 3, 2), ((-2.6, 1.4), 3, 1), ((-0.4, 0.4), 0, 0)]:
        with self.subTest(device=device, motion=motion):
          dilated_motion = torch.tensor(motion, device=device).view(1, 2, 1, 1).expand(2, 2, H, W)
          output = {'col': torch.rand(2, C, H, W, device=device), 'dilated_motion': dilated_motion,
                    'history_gate_logit': torch.zeros(2, 1, H, W, device=device)}
          previous = {'col': torch.rand_like(output['col'])}
          target = {'col': torch.rand_like(output['col']),
                    'docb': torch.full((2, 1, H, W), 0.5, device=device)}
          prev_target = {'col': torch.rand_like(output['col'])}
          fn = loss.SpatialTemporalLoss(loss.L1Loss(), 'col', lambda x: x, 32).to(device)
          parts = fn(output, target, previous, prev_target, torch.zeros_like(target['docb']))[1]
          mask = torch.full((2, 1, H, W), 0.5, device=device)
          mask[..., :columns] = 1.
          mask[..., H - rows:, :] = 1.
          error = torch.abs(output['col'] - target['col'])
          disocclusion = (error * mask).sum() / (mask.sum() + 1e-7)
          torch.testing.assert_close(parts['disocclusion'], disocclusion / C, rtol=1e-6, atol=0.)


if __name__ == '__main__':
  torch.set_num_threads(4)
  unittest.main()
