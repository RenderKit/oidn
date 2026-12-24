## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
import loss


# Returns the mask with every pixel as valid as the least valid of its 3x3 neighbors, like the loss
# dilates the mask of the target
def min_dilate(validity):
  return -torch.nn.functional.max_pool2d(-validity, 3, stride=1, padding=1)


class HistoryRejectionTests(unittest.TestCase):
  def setUp(self):
    self.devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])

  def make_loss(self):
    return loss.SpatialTemporalLoss(loss.L1Loss(), 'col', lambda x: x, 32)

  def make_inputs(self, device, dtype=torch.float32, N=2, H=5, W=9):
    output = {'col': torch.zeros(N, 3, H, W, device=device),
              'dilated_motion': torch.zeros(N, 2, H, W, device=device),
              'history_gate_logit': torch.zeros(N, 1, H, W, device=device,
                                                dtype=dtype, requires_grad=True)}
    previous = {'col': torch.zeros_like(output['col'])}
    target = {'col': torch.zeros_like(output['col']),
              'docb': torch.ones(N, 1, H, W, device=device)}
    prev_target = {'col': torch.zeros_like(output['col'])}
    history_age = torch.zeros(N, 1, H, W, device=device)
    return output, target, previous, prev_target, history_age

  # Returns the inputs of the loss with the depth of the target instead of its disocclusion mask, constant
  # in each frame, and without motion
  def make_depth_inputs(self, device, depth=4., prev_depth=4., depth_delta=0., N=2, H=5, W=9):
    output, target, previous, prev_target, history_age = self.make_inputs(device, N=N, H=H, W=W)
    del target['docb']
    target['z']      = torch.full((N, 1, H, W), depth, device=device)
    target['mvzb']   = torch.zeros(N, 3, H, W, device=device)
    prev_target['z'] = torch.full((N, 1, H, W), prev_depth, device=device)
    target['mvzb'][:, 2].fill_(depth_delta)
    return output, target, previous, prev_target, history_age

  def test_masked_value_and_gradient(self):
    for device in self.devices:
      for dtype in [torch.float32, torch.float16]:
        for kind in ['empty', 'full', 'partial', 'unequal']:
          with self.subTest(device=device, dtype=dtype, mask=kind):
            output, target, previous, prev_target, history_age = self.make_inputs(device, dtype)
            shape = output['history_gate_logit'].shape
            logits = torch.linspace(-8., 8., output['history_gate_logit'].numel(),
                                    device=device, dtype=dtype).reshape(shape)
            logits.flatten()[0] = -100.
            logits.flatten()[-1] = 100.
            output['history_gate_logit'] = logits.requires_grad_()
            validity = target['docb']
            if kind == 'full':
              validity.zero_()
            elif kind == 'partial':
              validity.fill_(0.5)
              validity[0, 0, 0, 0] = 0.
              validity[0, 0, 0, 1] = 1e-7
              validity[1, 0, -1, -1] = 0.
            elif kind == 'unequal':
              validity[0, 0, 0, 0] = 0.
              validity[1].zero_()
            with torch.autocast('cuda', enabled=(device == 'cuda' and dtype == torch.float16)):
              fn = self.make_loss().to(device)
              total, parts, _ = fn(output, target, previous, prev_target, history_age)

            mask = (min_dilate(validity) == 0.).float()
            mass = mask.sum().clamp_min(1.)
            reference = (torch.logaddexp(torch.zeros_like(logits.float()), logits.float())
                         * mask).sum() / mass
            torch.testing.assert_close(parts['history_gate'], reference)
            torch.testing.assert_close(total, reference * 0.01)
            self.assertEqual(parts['history_gate'].dtype, torch.float32)
            self.assertFalse(parts['history_gate'].requires_grad)
            self.assertTrue(torch.isfinite(total).item())
            total.backward()
            expected_gradient = (0.01 * logits.detach().float().sigmoid() * mask / mass).to(dtype)
            torch.testing.assert_close(logits.grad, expected_gradient)

  def test_first_frame_needs_no_history_gate_logit(self):
    for device in self.devices:
      with self.subTest(device=device):
        output, target, _, _, _ = self.make_inputs(device)
        del output['history_gate_logit']
        output['col'].fill_(0.5)
        target['docb'].zero_()
        total, parts, _ = self.make_loss().to(device)(output, target, None, None, None)
        self.assertEqual(set(parts), {'spatial'})
        self.assertEqual(total.item(), 0.5)

  def test_matches_separate_loss_terms_and_gradients(self):
    for device in self.devices:
      with self.subTest(device=device):
        torch.manual_seed(73)
        output, target, previous, prev_target, history_age = self.make_inputs(device, H=9, W=13)
        output['col'] = torch.rand_like(output['col']).requires_grad_()
        previous['col'] = torch.rand_like(previous['col']).requires_grad_()
        target['col'] = torch.rand_like(target['col'])
        prev_target['col'] = torch.rand_like(prev_target['col'])
        # A few pixels are disoccluded, entirely or partially, which the dilation of the mask spreads to
        # their neighbors, and some pixels come from outside the tile
        target['docb'] = torch.where(torch.rand_like(target['docb']) < 0.1,
                                     (torch.rand_like(target['docb']) * 2. - 1.).clamp(0., 1.), 1.)
        output['dilated_motion'] = torch.rand_like(output['dilated_motion']) * 2. - 1.
        output['history_gate_logit'] = torch.randn_like(output['history_gate_logit']).requires_grad_()

        history_age = torch.rand_like(history_age) * 12.
        fn = self.make_loss().to(device)
        total, parts, age = fn(output, target, previous, prev_target, history_age)
        motion = output['dilated_motion']
        spatial = (output['col'] - target['col']).abs().mean()
        # All terms use the dilated mask of the target, without the pixels from outside the tile
        validity = min_dilate(target['docb']) * loss.warp(torch.ones_like(target['docb']), motion,
                                                          mode='nearest', padding_mode='zeros')
        # The age is limited to the ramp of the temporal terms and scaled by the validity
        expected_age = (loss.warp(history_age, motion, mode='bilinear', padding_mode='zeros')
                        .clamp(max=7.) + 1.) * validity
        torch.testing.assert_close(age, expected_age, rtol=0., atol=0.)
        temporal_weight = expected_age / 8.
        residual = ((output['col'] - loss.warp(previous['col'], motion)) -
                    (target['col'] - loss.warp(prev_target['col'], motion))) * temporal_weight
        temporal = residual.abs().mean()
        temporal_low = loss.gaussian_low_pass(residual, fn.temporal_low_window) / \
                       loss.gaussian_low_pass(temporal_weight, fn.temporal_low_window).clamp_min(1e-6)
        temporal_low = (loss.temporal_low_penalty(temporal_low) * temporal_weight).mean()
        disoccluded = 1. - validity
        weighted_disocclusion = ((output['col'] - target['col']).abs() * disoccluded).sum() \
                                / (disoccluded.sum() + 1e-7)
        rejected = (validity == 0.).float()
        self.assertTrue(0. < rejected.mean().item() < 1.)
        history_gate = (torch.nn.functional.softplus(output['history_gate_logit']) * rejected).sum() \
                       / rejected.sum().clamp_min(1.)
        expected = spatial + 2. * temporal + 32. * temporal_low + weighted_disocclusion + 0.01 * history_gate
        expected_parts = {'spatial': spatial, 'temporal': temporal, 'temporal_low': temporal_low,
                          'disocclusion': weighted_disocclusion / 3., 'history_gate': history_gate}

        torch.testing.assert_close(total, expected, rtol=0., atol=0.)
        self.assertEqual(set(parts), set(expected_parts))
        for name, value in expected_parts.items():
          torch.testing.assert_close(parts[name], value, rtol=0., atol=0.)
        inputs = (output['col'], previous['col'], output['history_gate_logit'])
        actual_gradients = torch.autograd.grad(total, inputs)
        expected_gradients = torch.autograd.grad(expected, inputs)
        for index, (actual, reference) in enumerate(zip(actual_gradients, expected_gradients)):
          # On CUDA, the backward passes of grid sampling (atomic additions) and of the low-band
          # convolution are not bit-reproducible: the gradients of both images go through them.
          rtol, atol = (1e-6, 1e-9) if device == 'cuda' and index < 2 else (0., 0.)
          torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol)

  def test_fractional_support_is_rejected_only_next_to_disoccluded_pixels(self):
    for device in self.devices:
      with self.subTest(device=device):
        output, target, previous, prev_target, history_age = self.make_inputs(device)
        validity = target['docb']
        validity[..., :2] = 0.
        validity[..., 2] = 0.5       # next to disoccluded pixels: rejected with them
        validity[..., 4] = 2. ** -24 # the least that the mask can hold in FP16
        validity[..., 6] = 0.5
        total, _, _ = self.make_loss().to(device)(output, target, previous, prev_target, history_age)
        total.backward()
        gradient = output['history_gate_logit'].grad
        self.assertTrue(torch.all(gradient[..., :3] > 0.).item())
        self.assertTrue(torch.all(gradient[..., 3:] == 0.).item())

  def test_mask_is_dilated(self):
    # Both terms take a pixel for as disoccluded as the most disoccluded of its 3x3 neighbors
    for device in self.devices:
      with self.subTest(device=device):
        output, target, previous, prev_target, history_age = self.make_inputs(device, N=1)
        target['docb'][0, 0, 2, 4] = 0.   # disoccluded
        target['docb'][0, 0, 0, 0] = 0.25 # partially disoccluded
        output['col'][0, :, 2, 5] = 1.5   # an error next to the disoccluded pixel
        total, parts, _ = self.make_loss().to(device)(output, target, previous, prev_target, history_age)
        total.backward()
        rejected = torch.zeros_like(target['docb'], dtype=torch.bool)
        rejected[0, 0, 1:4, 3:6] = True
        gradient = output['history_gate_logit'].grad
        self.assertTrue(torch.all(gradient[rejected] > 0.).item())
        self.assertTrue(torch.all(gradient[~rejected] == 0.).item())
        # The disocclusion loss weights the 9 pixels around the disoccluded one by 1, and the 4 pixels
        # of the corner with the partially disoccluded one by 0.75
        torch.testing.assert_close(parts['disocclusion'],
                                   torch.tensor(1.5 / (9. + 4. * 0.75), device=device))

  def test_border_follows_the_tile(self):
    # The mask of the target has every pixel visible: only those whose nearest pixel in the previous
    # frame is outside the tile are rejected, and not their neighbors, as the dilation of the mask does
    # not include them
    for device in self.devices:
      for motion, rejected in [(0.4, False), (1., True)]:
        with self.subTest(device=device, motion=motion):
          output, target, previous, prev_target, history_age = self.make_inputs(device)
          output['dilated_motion'][:, 0].fill_(motion)
          total, parts, _ = self.make_loss().to(device)(output, target, previous, prev_target, history_age)
          total.backward()
          gradient = output['history_gate_logit'].grad
          self.assertTrue(torch.all(gradient[..., :-1] == 0.).item())
          if rejected:
            self.assertTrue(torch.all(gradient[..., -1] > 0.).item())
          else:
            self.assertEqual(parts['history_gate'].item(), 0.)
            self.assertTrue(torch.all(gradient == 0.).item())

  def test_half_precision_mask(self):
    # Training converts the targets to single precision, but the datasets load the mask in half
    # precision, in which the weights of this many pixels overflow when summed: a caller that passes it
    # as loaded gets the same loss
    for device in self.devices:
      with self.subTest(device=device):
        torch.manual_seed(73)
        output, target, previous, prev_target, history_age = self.make_inputs(device, N=1, H=300, W=300)
        output['col'] = torch.rand_like(output['col'])
        output['dilated_motion'] = torch.rand_like(output['dilated_motion']) * 2. - 1.
        output['history_gate_logit'] = torch.randn_like(output['history_gate_logit'])
        # The left half is disoccluded, the right half partially, and some pixels come from outside the
        # tile
        mask = (torch.rand_like(target['docb']) * 0.25).half()
        mask[..., :150] = 0.
        self.assertGreater((1. - min_dilate(mask.float())).sum().item(), torch.finfo(torch.float16).max)
        fn = self.make_loss().to(device)
        results = []
        for dtype in [torch.float32, torch.float16]:
          target['docb'] = mask.to(dtype)
          results.append(fn(output, target, previous, prev_target, history_age))
        (total, parts, age), (half_total, half_parts, half_age) = results
        self.assertGreater(parts['disocclusion'].item(), 0.)
        self.assertGreater(parts['history_gate'].item(), 0.)
        torch.testing.assert_close(half_total, total, rtol=0., atol=0.)
        self.assertEqual(set(half_parts), set(parts))
        for name, value in parts.items():
          torch.testing.assert_close(half_parts[name], value, rtol=0., atol=0.)
        torch.testing.assert_close(half_age, age, rtol=0., atol=0.)

  def test_configuration(self):
    # Temporal training gets the temporal loss with and without the disocclusion mask, spatial training
    # the spatial loss
    for aovs, timesteps in [(['docb'], '2'), ([], '2'), ([], '1')]:
      arguments = ['train.py', '--aovs', 'col', 'z', 'mvzb'] + aovs + \
                  ['--data', 'unused', '--filter', 'RT', '--device', 'cpu', '--compile', 'off',
                   '--num_timesteps', timesteps, '--spatial_loss', 'l1']
      with self.subTest(aovs=aovs, timesteps=timesteps), patch.object(sys, 'argv', arguments), \
           redirect_stdout(io.StringIO()):
        cfg = config.parse_args('train')
        self.assertEqual(cfg.aovs, {'col', 'z', 'mvzb'} | set(aovs))
        criterion = loss.get_loss_function(cfg)
        self.assertIsInstance(criterion, loss.SpatialLoss if timesteps == '1' else loss.SpatialTemporalLoss)

  def test_disocclusion_mask_is_preferred_to_the_depth(self):
    # The depth test rejects all history, as the depth doubles, which the disocclusion mask of the target
    # images keeps valid: the losses use the mask whenever the target images have it
    for device in self.devices:
      with self.subTest(device=device):
        output, target, previous, prev_target, history_age = self.make_depth_inputs(device, 8., 4.)
        output['col'].fill_(0.5)
        fn = self.make_loss().to(device)
        _, parts, _ = fn(output, target, previous, prev_target, history_age)
        self.assertAlmostEqual(parts['disocclusion'].item(), 0.5, places=5)
        self.assertGreater(parts['history_gate'].item(), 0.)
        target['docb'] = torch.ones_like(target['z'])
        _, parts, _ = fn(output, target, previous, prev_target, history_age)
        self.assertEqual(parts['disocclusion'].item(), 0.)
        self.assertEqual(parts['history_gate'].item(), 0.)

  def test_target_disocclusion_thresholds_and_depth_delta(self):
    # Without the disocclusion mask, the depth of the target is tested with the strict threshold of the
    # input mask of the model for the disocclusion loss and a loose one for the history gate loss: the
    # history is valid if the depth after the motion is less than that threshold or 25% farther or nearer
    # than in the previous frame. The previous depth is 4.
    strict = loss.DISOCCLUSION_THRESHOLD
    for device in self.devices:
      for depth, delta, disoccluded, rejected in [(4., 0., False, False), (4.1, 0., True, False),
                                                  (4. * (1. + 0.96 * strict), 0., False, False),
                                                  (4. * (1. + 1.04 * strict), 0., True, False),
                                                  (4.996, 0., True, False), (5.004, 0., True, True),
                                                  (6., 0., True, True), (6., -2., False, False),
                                                  (4., 2., True, True), (3.2, 0., True, False)]:
        with self.subTest(device=device, depth=depth, delta=delta):
          output, target, previous, prev_target, history_age = \
            self.make_depth_inputs(device, depth, 4., delta)
          output['col'].fill_(0.5)
          total, parts, _ = self.make_loss().to(device)(output, target, previous, prev_target, history_age)
          # The disocclusion loss is the error of the disoccluded pixels, which are all or none
          self.assertAlmostEqual(parts['disocclusion'].item(), 0.5 if disoccluded else 0., places=5)
          expected = torch.tensor(2., device=device).log() if rejected else torch.tensor(0., device=device)
          torch.testing.assert_close(parts['history_gate'], expected)
          total.backward()
          gradient = output['history_gate_logit'].grad
          self.assertTrue(torch.all(gradient > 0.).item() if rejected else torch.all(gradient == 0.).item())

  def test_depth_masks_match_separate_masks_loss_and_gradients(self):
    for device in self.devices:
      with self.subTest(device=device):
        torch.manual_seed(73)
        output, target, previous, prev_target, history_age = self.make_depth_inputs(device)
        output['col'] = torch.rand_like(output['col']).requires_grad_()
        previous['col'] = torch.rand_like(previous['col']).requires_grad_()
        target['col'] = torch.rand_like(target['col'])
        prev_target['col'] = torch.rand_like(prev_target['col'])
        # The right part of the image is much farther than in the previous frame
        target['z'] = 4. + 4. * torch.rand_like(target['z'])
        target['z'][..., 5:] = 16.
        prev_target['z'] = 4. + 4. * torch.rand_like(prev_target['z'])
        target['mvzb'][:, 2] = torch.rand_like(target['mvzb'][:, 2]) * 0.2 - 0.1
        output['dilated_motion'] = torch.rand_like(output['dilated_motion']) * 2. - 1.
        output['history_gate_logit'] = torch.randn_like(output['history_gate_logit']).requires_grad_()

        history_age = torch.rand_like(history_age) * 12.
        fn = self.make_loss().to(device)
        total, parts, age = fn(output, target, previous, prev_target, history_age)
        motion = output['dilated_motion']
        spatial = (output['col'] - target['col']).abs().mean()
        mask_args = (target['z'], target['mvzb'][:, 2:3], loss.dilate(prev_target['z'], mode='min'), motion)
        # The mask of the disocclusion loss is the validity that scales the age as well
        validity = loss.get_disocclusion_mask(*mask_args, threshold=loss.DISOCCLUSION_THRESHOLD)
        # The age is limited to the ramp of the temporal terms and scaled by the validity
        expected_age = (loss.warp(history_age, motion, mode='bilinear', padding_mode='zeros')
                        .clamp(max=7.) + 1.) * validity
        torch.testing.assert_close(age, expected_age, rtol=0., atol=0.)
        temporal_weight = expected_age / 8.
        residual = ((output['col'] - loss.warp(previous['col'], motion)) -
                    (target['col'] - loss.warp(prev_target['col'], motion))) * temporal_weight
        temporal = residual.abs().mean()
        temporal_low = loss.gaussian_low_pass(residual, fn.temporal_low_window) / \
                       loss.gaussian_low_pass(temporal_weight, fn.temporal_low_window).clamp_min(1e-6)
        temporal_low = (loss.temporal_low_penalty(temporal_low) * temporal_weight).mean()
        disoccluded = 1. - validity
        self.assertTrue(0. < disoccluded.mean().item() < 1.)
        weighted_disocclusion = ((output['col'] - target['col']).abs() * disoccluded).sum() \
                                / (disoccluded.sum() + 1e-7)
        rejected = (loss.get_disocclusion_mask(*mask_args, threshold=0.25) == 0.).float()
        self.assertTrue(0. < rejected.mean().item() < disoccluded.mean().item())
        history_gate = (torch.nn.functional.softplus(output['history_gate_logit']) * rejected).sum() \
                       / rejected.sum().clamp_min(1.)
        expected = spatial + 2. * temporal + 32. * temporal_low + weighted_disocclusion + 0.01 * history_gate
        expected_parts = {'spatial': spatial, 'temporal': temporal, 'temporal_low': temporal_low,
                          'disocclusion': weighted_disocclusion / 3., 'history_gate': history_gate}

        torch.testing.assert_close(total, expected, rtol=0., atol=0.)
        self.assertEqual(set(parts), set(expected_parts))
        for name, value in expected_parts.items():
          torch.testing.assert_close(parts[name], value, rtol=0., atol=0.)
        inputs = (output['col'], previous['col'], output['history_gate_logit'])
        actual_gradients = torch.autograd.grad(total, inputs)
        expected_gradients = torch.autograd.grad(expected, inputs)
        for index, (actual, reference) in enumerate(zip(actual_gradients, expected_gradients)):
          # On CUDA, the backward passes of grid sampling (atomic additions) and of the low-band
          # convolution are not bit-reproducible: the gradients of both images go through them.
          rtol, atol = (1e-6, 1e-9) if device == 'cuda' and index < 2 else (0., 0.)
          torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol)

  def test_depth_masks_have_no_host_scalar_threshold_when_compiled(self):
    graphs = []
    host_scalars = []

    def backend(graph, inputs):
      graphs.append(graph)
      for node in graph.graph.nodes:
        value = node.meta.get('example_value')
        if node.op == 'placeholder' and isinstance(value, torch.Tensor) and \
           value.device.type == 'cpu' and value.ndim == 0 and value.dtype == torch.float64:
          host_scalars.append(node.name)
      return graph.forward

    inputs = self.make_depth_inputs('cpu', 4.2, 4.)
    criterion = self.make_loss()
    expected, expected_parts = criterion(*inputs)[:2]
    criterion.compile(backend=backend)
    for _ in range(3):
      total, parts = criterion(*inputs)[:2]
      torch.testing.assert_close(total, expected, rtol=0., atol=0.)
      for name, value in expected_parts.items():
        torch.testing.assert_close(parts[name], value, rtol=0., atol=0.)
    self.assertTrue(graphs)
    # Scalar thresholds that alternate between calls would become a runtime CPU float64 input.
    self.assertEqual(host_scalars, [])

  def test_depth_masks_reject_no_fractional_support(self):
    # The previous depth is 4 left of column 5 and 8 from there, which dilation moves to column 6. With
    # half a pixel of motion, the pixels sample the previous frame half way between two columns.
    for device in self.devices:
      with self.subTest(device=device):
        output, target, previous, prev_target, history_age = self.make_depth_inputs(device, 8., 4.)
        prev_target['z'][..., 5:] = 8.
        output['dilated_motion'][:, 0].fill_(0.5)
        total, _, _ = self.make_loss().to(device)(output, target, previous, prev_target, history_age)
        total.backward()
        gradient = output['history_gate_logit'].grad
        # The history is valid in columns 6 and 7, half valid in column 5 and the last one, which is next
        # to the border, and invalid in columns 0 to 4: the history gate loss rejects only the latter
        rejected = torch.zeros(9, dtype=torch.bool, device=device)
        rejected[:5] = True
        self.assertTrue(torch.all(gradient[..., rejected] > 0.).item())
        self.assertTrue(torch.all(gradient[..., ~rejected] == 0.).item())

  def test_depth_masks_border(self):
    # With the same depth in both frames, only the pixels whose history is outside the tile are rejected
    for device in self.devices:
      for motion, rejected in [(0.5, False), (1., True)]:
        with self.subTest(device=device, motion=motion):
          output, target, previous, prev_target, history_age = self.make_depth_inputs(device)
          output['dilated_motion'][:, 0].fill_(motion)
          total, parts, _ = self.make_loss().to(device)(output, target, previous, prev_target, history_age)
          total.backward()
          gradient = output['history_gate_logit'].grad
          self.assertTrue(torch.all(gradient[..., :-1] == 0.).item())
          if rejected:
            self.assertTrue(torch.all(gradient[..., -1] > 0.).item())
          else:
            self.assertEqual(parts['history_gate'].item(), 0.)
            self.assertTrue(torch.all(gradient == 0.).item())


if __name__ == '__main__':
  torch.set_num_threads(4)
  unittest.main()
