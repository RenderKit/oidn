## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import math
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

# Gaussian filter by explicit matrices: row i holds the window centered on pixel i, without the taps
# outside the image
def filter_matrix(size, device, sigma=4.5):
  offset = torch.arange(size, dtype=torch.float64, device=device)
  offset = offset[None, :] - offset[:, None]
  return torch.exp(-offset ** 2 / (2. * sigma ** 2)) * (offset.abs() <= math.ceil(3. * sigma))

# Low-pass filter of the weighted residual as the mean over the taps with their weights
def weighted_low_pass(residual, weight):
  H, W = residual.shape[-2:]
  filter = lambda x: filter_matrix(H, x.device) @ x.double() @ filter_matrix(W, x.device).T
  return filter(residual * weight) / filter(weight).clamp_min(1e-6)


class HistoryAgeTests(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(73)
    self.devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])

  def make_loss(self, device, num_timesteps=32):
    return loss.SpatialTemporalLoss(loss.L1Loss(), 'col', lambda x: x, num_timesteps).to(device)

  # Frames with zero motion and a static reference, so the temporal residual is output - previous, and
  # with a closed history gate, so the history gate loss is zero
  def make_frames(self, device, residual, validity=None):
    N, C, H, W = residual.shape
    previous = {'col': torch.rand(N, C, H, W, device=device)}
    output = {'col': (previous['col'] + residual).requires_grad_(),
              'dilated_motion': torch.zeros(N, 2, H, W, device=device),
              'history_gate_logit': torch.full((N, 1, H, W), -torch.inf, device=device)}
    target = {'col': torch.rand(N, C, H, W, device=device),
              'docb': torch.ones(N, 1, H, W, device=device) if validity is None else validity}
    return output, target, previous, dict(target)

  def test_age_counts_valid_frames_up_to_the_ramp(self):
    for device in self.devices:
      with self.subTest(device=device):
        fn = self.make_loss(device)
        N, H, W = 2, 6, 8
        frames = self.make_frames(device, torch.zeros(N, 3, H, W, device=device))
        output, target, previous, prev_target = frames
        _, parts, age = fn(output, target, None, None, None)
        self.assertEqual(set(parts), {'spatial'})
        self.assertEqual(age.shape, (N, 1, H, W))
        self.assertEqual(age.dtype, torch.float32)
        self.assertFalse(age.any().item())
        for frame in range(1, 12):
          _, _, age = fn(output, target, previous, prev_target, age)
          torch.testing.assert_close(age, torch.full_like(age, min(frame, 8)), rtol=0., atol=1e-5)
          self.assertFalse(age.requires_grad)

  def test_validity_scales_the_age(self):
    for device in self.devices:
      with self.subTest(device=device):
        fn = self.make_loss(device)
        N, H, W = 2, 9, 12
        frames = self.make_frames(device, torch.zeros(N, 3, H, W, device=device))
        output, target, previous, prev_target = frames
        valid = torch.ones(N, 1, H, W, device=device)
        disoccluded = valid.clone()
        disoccluded[:, :, 2:4, 3:6] = 0. # invalid history starts over, with its neighbors
        disoccluded[:, :, 7, 10] = .5    # partly valid history loses a part of its age
        age = fn(output, target, None, None, None)[2]
        expected = torch.zeros_like(valid)
        for validity in [valid, valid, disoccluded, valid, valid]:
          target['docb'] = validity
          _, _, age = fn(output, target, previous, prev_target, age)
          expected = (expected.clamp(max=7.) + 1.) * min_dilate(validity)
          torch.testing.assert_close(age, expected, rtol=0., atol=1e-5)
        self.assertAlmostEqual(age[0, 0, 0, 0].item(), 5., places=4)
        self.assertAlmostEqual(age[0, 0, 2, 3].item(), 2., places=4)
        self.assertAlmostEqual(age[0, 0, 1, 2].item(), 2., places=4)   # next to the disoccluded pixels
        self.assertAlmostEqual(age[0, 0, 7, 10].item(), 3.5, places=4) # (2 + 1) / 2 + 2
        self.assertAlmostEqual(age[0, 0, 8, 11].item(), 3.5, places=4) # its neighbor

        # History that stays partly valid keeps a low age: v / (1 - v) frames
        target['docb'] = torch.full_like(valid, .75)
        for _ in range(60):
          _, _, age = fn(output, target, previous, prev_target, age)
        torch.testing.assert_close(age, torch.full_like(age, 3.))

  def test_age_follows_motion(self):
    for device in self.devices:
      with self.subTest(device=device):
        fn = self.make_loss(device)
        N, H, W = 2, 6, 8
        frames = self.make_frames(device, torch.zeros(N, 3, H, W, device=device))
        output, target, previous, prev_target = frames
        output['dilated_motion'][:, 0].fill_(1.) # the history of a pixel is one pixel to its right
        column = torch.arange(W, dtype=torch.float32, device=device)
        _, _, age = fn(output, target, previous, prev_target, column.expand(N, 1, H, W).contiguous())
        expected = column + 2.
        expected[-1] = 0. # the history of the last column is outside the tile
        torch.testing.assert_close(age, expected.expand(N, 1, H, W), rtol=0., atol=1e-5)

  # The ramp is 8 frames long, or half of the training sequence if that is less
  def test_ramp_is_at_most_half_of_the_sequence(self):
    for device in self.devices:
      for num_timesteps, ramp in [(2, 1), (3, 1), (4, 2), (8, 4), (15, 7), (16, 8), (32, 8), (64, 8)]:
        with self.subTest(device=device, num_timesteps=num_timesteps):
          fn = self.make_loss(device, num_timesteps)
          self.assertEqual(fn.temporal_age_ramp, ramp)
          frames = self.make_frames(device, torch.full((2, 3, 17, 19), .25, device=device))
          output, target, previous, prev_target = frames
          age = fn(output, target, None, None, None)[2]
          for frame in range(1, ramp + 3):
            _, parts, age = fn(output, target, previous, prev_target, age)
            expected_age = min(frame, ramp)
            torch.testing.assert_close(age, torch.full_like(age, expected_age), rtol=0., atol=1e-5)
            weight = expected_age / ramp
            torch.testing.assert_close(parts['temporal'], torch.tensor(.25 * weight, device=device))
            expected_low = torch.tensor((.25 - .003 / 2) * weight, device=device)
            torch.testing.assert_close(parts['temporal_low'], expected_low)

  def test_temporal_terms_ramp_up_with_age(self):
    for device in self.devices:
      for mixed in ([False, True] if device == 'cuda' else [False]):
        for prev_age, weight in [(0., 1. / 8.), (1., 2. / 8.), (3., 4. / 8.), (6., 7. / 8.),
                                 (7., 1.), (8., 1.), (30., 1.)]:
          with self.subTest(device=device, mixed=mixed, prev_age=prev_age):
            fn = self.make_loss(device)
            output, target, previous, prev_target = \
              self.make_frames(device, torch.full((2, 3, 17, 19), .25, device=device))
            with torch.autocast('cuda', enabled=mixed):
              _, parts, age = fn(output, target, previous, prev_target,
                                 torch.full_like(target['docb'], prev_age))
            torch.testing.assert_close(parts['temporal'], torch.tensor(.25 * weight, device=device))
            # The low band is the mean over the weighted taps, charged with the weight of the pixel
            expected_low = torch.tensor((.25 - .003 / 2) * weight, device=device)
            torch.testing.assert_close(parts['temporal_low'], expected_low)
            self.assertEqual(age.dtype, torch.float32)

  def test_invalid_history_is_not_charged(self):
    for device in self.devices:
      with self.subTest(device=device):
        fn = self.make_loss(device)
        N, H, W = 2, 32, 48
        validity = torch.ones(N, 1, H, W, device=device)
        validity[:, :, 8:20, 10:30] = 0.
        validity[:, :, 24:28, 36:44] = .5
        frames = self.make_frames(device, torch.randn(N, 3, H, W, device=device) * .1, validity)
        output, target, previous, prev_target = frames
        total, parts, age = fn(output, target, previous, prev_target, torch.full_like(validity, 8.))
        weight = min_dilate(validity)
        torch.testing.assert_close(age, weight * 8., rtol=0., atol=1e-5)

        residual = (output['col'] - previous['col']) * weight
        temporal = residual.abs().mean()
        temporal_low = weighted_low_pass(output['col'] - previous['col'], weight)
        temporal_low = (loss.temporal_low_penalty(temporal_low) * weight).mean().float()
        spatial = (output['col'] - target['col']).abs().mean()
        disoccluded = 1. - weight
        disocclusion = ((output['col'] - target['col']).abs() * disoccluded).sum() \
                       / (disoccluded.sum() + 1e-7)
        torch.testing.assert_close(parts['temporal'], temporal.detach(), rtol=1e-6, atol=0.)
        torch.testing.assert_close(parts['temporal_low'], temporal_low.detach(), rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(total, spatial + temporal * 2. + temporal_low * 32. + disocclusion,
                                   rtol=1e-5, atol=1e-7)

        # Only the spatial and the disocclusion loss reach the pixels with invalid history
        gradient = torch.autograd.grad(total, output['col'], retain_graph=True)[0]
        other_gradient = torch.autograd.grad(spatial + disocclusion, output['col'])[0]
        mask = (weight == 0.).expand_as(gradient)
        torch.testing.assert_close(gradient[mask], other_gradient[mask], rtol=0., atol=1e-9)
        self.assertGreater((gradient - other_gradient)[~mask].abs().max().item(), 0.)

  # The low band of a pixel is the mean over the pixels with valid history around it: whatever the
  # residual is where the history is invalid, it is neither averaged in nor charged
  def test_low_band_leaves_out_invalid_history(self):
    for device in self.devices:
      with self.subTest(device=device):
        fn = self.make_loss(device)
        N, H, W = 2, 40, 56
        validity = torch.ones(N, 1, H, W, device=device)
        validity[:, :, 10:22, 14:40] = 0.
        validity[:, :, :3, :] = 0.
        residual = torch.full((N, 3, H, W), .25, device=device)
        residual[(validity == 0.).expand_as(residual)] = 100.
        output, target, previous, prev_target = self.make_frames(device, residual, validity)
        _, parts, _ = fn(output, target, previous, prev_target, torch.full_like(validity, 8.))
        weight = min_dilate(validity).mean()
        torch.testing.assert_close(parts['temporal'], .25 * weight, rtol=1e-5, atol=0.)
        torch.testing.assert_close(parts['temporal_low'], (.25 - .003 / 2) * weight, rtol=1e-5, atol=0.)


if __name__ == '__main__':
  torch.set_num_threads(4)
  unittest.main()
