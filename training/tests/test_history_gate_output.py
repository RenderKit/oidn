## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loss import L1Loss, SpatialTemporalLoss
from model import KPUNet


class HistoryGateOutputTests(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(73)
    self.devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])

  # Returns the input and the target of a frame: the target has the disocclusion mask, and the depth and the
  # motion vectors for the loss that uses them without the mask
  def make_frame(self, device, depth, docb=1.):
    input = {'col': torch.rand(1, 3, 32, 32, device=device),
             'z': torch.full((1, 1, 32, 32), depth, device=device),
             'mvzb': torch.zeros(1, 3, 32, 32, device=device),
             'jitter_offset': torch.zeros(1, 2, 1, 1, device=device)}
    target = {'col': torch.rand(1, 3, 64, 64, device=device),
              'docb': torch.full((1, 1, 64, 64), docb, device=device),
              'z': torch.full((1, 1, 64, 64), depth, device=device),
              'mvzb': torch.zeros(1, 3, 64, 64, device=device)}
    return input, target

  def make_model(self, device, inference_only=False, quantize=8):
    return KPUNet({'col', 'z', 'mvzb'}, lambda x: x, num_timesteps=32, quantize=quantize,
                  inference_only=inference_only).to(device)

  def test_feature_groups_share_the_gate(self):
    # The output filter of the runtime reads the first 20 features of the finest level, and the input
    # pyramid those from 16: the history gate is the last that the output filter reads
    fch = self.make_model('cpu').fch
    self.assertEqual({name: (channels.start, channels.stop) for name, channels in fch.items()},
                     {'filter': (0, 9), 'upsample': (9, 13), 'blend': (13, 14), 'hidden': (14, 18),
                      'hidden_blend': (18, 19), 'hist_gate': (19, 20), 'resample': (20, 29),
                      'hist_blend': (29, 30)})

  def test_eval_logits_and_inference_outputs(self):
    for device in self.devices:
      with self.subTest(device=device):
        # Without quantization, as the inference-only model also quantizes the extracted features
        model = self.make_model(device, quantize=None).eval()
        inference = self.make_model(device, inference_only=True, quantize=None).eval()
        inference.load_state_dict(model.state_dict())
        features = []
        hook = model.feature_extract.register_forward_hook(
          lambda module, args, result: features.append(result[0]))
        history = inference_history = None
        with torch.no_grad():
          for depth in [2., 4., 4.]:
            input, _ = self.make_frame(device, depth)
            if history is None:
              history           = model.get_initial_history(input, (64, 64))
              inference_history = inference.get_initial_history(input, (64, 64))
            output, history = model(input, history, output_size=(64, 64))
            reference, inference_history = inference(input, inference_history, output_size=(64, 64))
            self.assertNotIn('history_gate_logit', reference)
            self.assertEqual(set(output), set(reference) | {'history_gate_logit'})
            torch.testing.assert_close(output['history_gate_logit'],
                                       features.pop()[:, model.fch['hist_gate']], rtol=0., atol=0.)
            for key in reference:
              torch.testing.assert_close(output[key], reference[key], rtol=0., atol=0.)
            self.assertEqual(set(history), set(inference_history))
            for key in history:
              torch.testing.assert_close(history[key], inference_history[key], rtol=0., atol=0.)
        hook.remove()

  def test_recurrent_loss_backward(self):
    # With the disocclusion mask of the target, and with the depth of the target without it
    for device in self.devices:
      for mixed in ([False, True] if device == 'cuda' else [False]):
        for docb in [True, False]:
          with self.subTest(device=device, mixed=mixed, docb=docb):
            self.check_recurrent_loss_backward(device, mixed, docb)

  def check_recurrent_loss_backward(self, device, mixed, docb):
    model = self.make_model(device).train()
    fn = SpatialTemporalLoss(L1Loss(), 'col', lambda x: x, 32).to(device)
    history = prev_output = prev_target = history_age = None
    total = 0.
    with torch.autocast('cuda', enabled=mixed):
      # The second frame is disoccluded everywhere, by its mask and by its depth
      for depth, validity in [(2., 1.), (4., 0.)]:
        input, target = self.make_frame(device, depth, validity)
        if not docb:
          del target['docb']
        if history is None:
          history = model.get_initial_history(input, (64, 64))
        output, history = model(input, history, output_size=(64, 64))
        step_loss, parts, history_age = fn(output, target, prev_output, prev_target, history_age)
        total = total + step_loss
        if prev_output is None:
          self.assertEqual(set(parts), {'spatial'})
        else:
          self.assertGreater(parts['history_gate'].item(), 0.)
          self.assertFalse(parts['history_gate'].requires_grad)
        prev_output, prev_target = output, target
    scaler = torch.amp.GradScaler(enabled=mixed)
    scaler.scale(total / 2.).backward()
    for name, param in model.named_parameters():
      if param.requires_grad:
        self.assertIsNotNone(param.grad, name)
        self.assertTrue(torch.isfinite(param.grad).all(), name)

  def test_all_frames_run_the_same_compiled_code(self):
    # The tensors of the initial history are like those of the history that the model returns in all that
    # compiled code is specialized for (size, precision, gradients, memory layout), so the first frame
    # runs the code of the others: compiling again is an error here. Training has the frames of a batch
    # of padded tiles, inference has a padded output, and both use mixed precision on the GPU.
    for device in self.devices:
      for training in [True, False]:
        with self.subTest(device=device, training=training):
          self.check_frames_compile_once(device, training)

  def check_frames_compile_once(self, device, training):
    N, T, H, W = (2, 3, 32, 32) if training else (1, 3, 40, 72)
    OH, OW = 2 * H, 2 * W
    model = self.make_model(device, inference_only=not training).train(training)
    frames = {'col': torch.rand(N, T, 3, H, W, device=device),
              'z': torch.rand(N, T, 1, H, W, device=device) + 1.,
              'mvzb': torch.rand(N, T, 3, H, W, device=device),
              'jitter_offset': torch.rand(N, T, 2, 1, 1, device=device) - 0.5}
    if training:
      # The tiles are padded to the size of the output
      for aov in ['col', 'z', 'mvzb']:
        frames[aov] = F.pad(frames[aov], (0, OW - W, 0, OH - H))
      output_size = None
      kwargs = dict(input_size=torch.tensor([[H, W]] * N, device=device))
    else:
      output_size = (OH, OW)
      kwargs = dict(output_size=output_size, padded_output_size=model.get_padded_size(output_size))
      self.assertNotEqual(kwargs['padded_output_size'], output_size)

    torch._dynamo.reset()
    compiled = torch.compile(model, backend='eager')
    with torch.set_grad_enabled(training), torch.autocast('cuda', enabled=(device == 'cuda')), \
         torch._dynamo.config.patch(error_on_recompile=True):
      for t in range(T):
        input = {aov: frame[:, t] for aov, frame in frames.items()}
        if t == 0:
          history = model.get_initial_history(input, output_size)
        output, history = compiled(input, history, **kwargs)
        self.assertEqual(tuple(output['col'].shape), (N, 3, OH, OW))

  def test_shared_gate_hidden_retention_and_gradients(self):
    for device in self.devices:
      model = self.make_model(device).eval()
      input, _ = self.make_frame(device, 4.)
      for gate_logit in [-1000., 0., 1000.]:
        with self.subTest(device=device, gate_logit=gate_logit):
          # Fix the predicted features to isolate the explicit history blend from
          # the feature extractor's own dependence on its recurrent inputs.
          features = [torch.zeros(1, channels, 64 >> level, 64 >> level, device=device)
                      for level, channels in enumerate(model.feature_extract.out_channels)]
          features[0][:, model.fch['hist_gate']] = gate_logit
          features[0].requires_grad_()
          with patch.object(model.feature_extract, 'forward', return_value=features):
            with torch.no_grad():
              _, history = model(input, model.get_initial_history(input, (64, 64)), output_size=(64, 64))
            # The first frame initializes the new state without any gate attenuation.
            torch.testing.assert_close(history['hidden'], torch.full_like(history['hidden'], .5),
                                       rtol=0., atol=0.)
            previous_hidden = torch.full_like(history['hidden'], .75, requires_grad=True)
            history['hidden'] = previous_hidden
            _, history = model(input, history, output_size=(64, 64))

          gate = torch.sigmoid(features[0].detach()[:, model.fch['hist_gate']])
          weight = .5 * gate * model.accum_scale
          expected = .5 + weight * .25
          torch.testing.assert_close(history['hidden'], expected.expand_as(previous_hidden),
                                     rtol=0., atol=0.)
          history['hidden'].sum().backward()
          torch.testing.assert_close(previous_hidden.grad, weight.expand_as(previous_hidden),
                                     rtol=0., atol=0.)
          gradient = features[0].grad
          self.assertTrue(torch.isfinite(gradient).all())
          # Both recurrence controls receive reconstruction gradients; neither is detached.
          gate_gradient = model.hidden_channels * .25 * .5 * model.accum_scale * gate * (1-gate)
          blend_gradient = model.hidden_channels * .25 * .25 * gate * model.accum_scale
          torch.testing.assert_close(gradient[:, model.fch['hist_gate']], gate_gradient,
                                     rtol=0., atol=0.)
          torch.testing.assert_close(gradient[:, model.fch['hidden_blend']], blend_gradient,
                                     rtol=0., atol=0.)
          torch.testing.assert_close(gradient[:, model.fch['hidden']],
                                     (.25*(1-weight)).expand_as(previous_hidden), rtol=0., atol=0.)


if __name__ == '__main__':
  torch.set_num_threads(4)
  unittest.main()
