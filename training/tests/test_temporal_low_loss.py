## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import loss


# Gaussian low-pass by explicit matrices: row i holds the window centered on pixel i, normalized
# over its taps inside the image
def low_pass_matrix(size, device, sigma=4.5):
  offset = torch.arange(size, dtype=torch.float64, device=device)
  offset = offset[None, :] - offset[:, None]
  window = torch.exp(-offset ** 2 / (2. * sigma ** 2)) * (offset.abs() <= math.ceil(3. * sigma))
  return window / window.sum(dim=1, keepdim=True)

def low_pass(x):
  H, W = x.shape[-2:]
  return low_pass_matrix(H, x.device) @ x.double() @ low_pass_matrix(W, x.device).T


class TemporalLowLossTests(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(73)
    self.devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])

  def make_loss(self, device):
    return loss.SpatialTemporalLoss(loss.L1Loss(), 'col', lambda x: x, 32).to(device)

  # Frames with zero motion, a static reference and valid history, so the temporal residual is
  # output - previous, and with a closed history gate, so the history gate loss is zero
  def make_frames(self, device, residual):
    N, C, H, W = residual.shape
    previous = {'col': torch.rand(N, C, H, W, device=device)}
    output = {'col': (previous['col'] + residual).requires_grad_(),
              'dilated_motion': torch.zeros(N, 2, H, W, device=device),
              'history_gate_logit': torch.full((N, 1, H, W), -torch.inf, device=device)}
    target = {'col': torch.rand(N, C, H, W, device=device),
              'docb': torch.ones(N, 1, H, W, device=device)}
    return output, target, previous, dict(target)

  # Mature history, so the temporal terms are charged in full
  def evaluate(self, fn, frames, mixed=False):
    output, target, previous, prev_target = frames
    history_age = torch.full_like(target['docb'], 8.)
    with torch.autocast('cuda', enabled=mixed):
      return fn(output, target, previous, prev_target, history_age)[:2]

  def test_coherent_residual_is_charged_and_alternating_residual_cancels(self):
    for device in self.devices:
      for H, W in [(32, 48), (17, 19), (5, 40)]:
        with self.subTest(device=device, size=(H, W)):
          fn = self.make_loss(device)
          uniform = torch.full((2, 3, H, W), .25, device=device)
          _, parts = self.evaluate(fn, self.make_frames(device, uniform))
          torch.testing.assert_close(parts['temporal'], torch.tensor(.25, device=device))
          # The border keeps the full value: padding is not averaged in.
          torch.testing.assert_close(parts['temporal_low'], torch.tensor(.25 - .003 / 2, device=device))
      with self.subTest(device=device, pattern='checkerboard'):
        fn = self.make_loss(device)
        h, w = torch.meshgrid(torch.arange(32, device=device), torch.arange(48, device=device),
                              indexing='ij')
        checkerboard = (((h + w) % 2) * .5 - .25).expand(2, 3, -1, -1)
        _, parts = self.evaluate(fn, self.make_frames(device, checkerboard))
        torch.testing.assert_close(parts['temporal'], torch.tensor(.25, device=device))
        # Only the truncated windows at the image corners leave a remainder.
        self.assertLess(parts['temporal_low'].item(), 1e-3)

  # A pattern is charged the same wherever it lies: the filter has no preferred grid.
  def test_shifted_pattern_is_charged_equally(self):
    for device in self.devices:
      with self.subTest(device=device):
        fn = self.make_loss(device)
        w = torch.arange(2048, device=device)
        stripes = (((w // 16) % 2) * .5 - .25).expand(2, 3, 32, -1)
        values = [self.evaluate(fn, self.make_frames(device, torch.roll(stripes, shift, dims=-1)))[1]
                  ['temporal_low'] for shift in (0, 4, 8)]
        self.assertGreater(values[0].item(), .1)
        # Only the windows truncated by the left and right borders see the shift.
        for value in values[1:]:
          torch.testing.assert_close(value, values[0], rtol=.01, atol=0.)

  def test_huber_value_and_slope(self):
    for device in self.devices:
      with self.subTest(device=device):
        x = torch.tensor([-.006, -.003, -.0015, 0., .0015, .003, .006], device=device, requires_grad=True)
        penalty = loss.temporal_low_penalty(x)
        expected = torch.tensor([.0045, .0015, .000375, 0., .000375, .0015, .0045], device=device)
        slope = torch.tensor([-1., -1., -.5, 0., .5, 1., 1.], device=device)
        torch.testing.assert_close(penalty, expected, rtol=1e-6, atol=0.)
        torch.testing.assert_close(torch.autograd.grad(penalty.sum(), x)[0], slope, rtol=1e-6, atol=0.)

  def test_value_and_gradient_match_reference(self):
    for device in self.devices:
      for H, W in [(32, 32), (20, 35), (7, 16)]:
        for mixed in ([False, True] if device == 'cuda' else [False]):
          with self.subTest(device=device, size=(H, W), mixed=mixed):
            fn = self.make_loss(device)
            residual = torch.randn(2, 3, H, W, device=device) * .1
            frames = self.make_frames(device, residual)
            output, target, previous, _ = frames
            total, parts = self.evaluate(fn, frames, mixed)
            actual_residual = output['col'] - previous['col']
            magnitude = low_pass(actual_residual).abs()
            temporal_low = torch.where(magnitude < .003, magnitude.square() / .006,
                                       magnitude - .0015).mean().float()
            reference = torch.abs(output['col'] - target['col']).mean() + \
                        torch.abs(actual_residual).mean() * 2. + temporal_low * 32.
            torch.testing.assert_close(parts['temporal_low'], temporal_low.detach(), rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(total, reference, rtol=1e-5, atol=1e-7)
            self.assertFalse(parts['temporal_low'].requires_grad)
            actual_grad = torch.autograd.grad(total, output['col'], retain_graph=True)[0]
            expected_grad = torch.autograd.grad(reference, output['col'])[0]
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-7)

  def test_first_frame_has_no_temporal_terms(self):
    for device in self.devices:
      with self.subTest(device=device):
        fn = self.make_loss(device)
        output, target, _, _ = self.make_frames(device, torch.zeros(2, 3, 17, 19, device=device))
        total, parts = fn(output, target, None, None, None)[:2]
        self.assertEqual(set(parts), {'spatial'})
        torch.testing.assert_close(total, torch.abs(output['col'] - target['col']).mean())


if __name__ == '__main__':
  torch.set_num_threads(4)
  unittest.main()
