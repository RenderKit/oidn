## Copyright 2018 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import *
from util import *
from image import *
from ssim import SSIM, MS_SSIM
from filtering import *

def get_loss_function(cfg):
  spatial_loss_fn = get_spatial_loss_function(cfg)
  main_aov = get_main_aov(cfg.aovs)
  transfer_fn, _ = get_transfer_function(cfg)

  if cfg.num_timesteps == 1:
    return SpatialLoss(spatial_loss_fn, main_aov, transfer_fn)
  else:
    return SpatialTemporalLoss(spatial_loss_fn, main_aov, transfer_fn, cfg.num_timesteps)

def get_spatial_loss_function(cfg):
  num_channels = len(get_model_aov_channels(get_main_aov(cfg.aovs)))
  type = cfg.spatial_loss

  if type == 'l1':
    return L1Loss()
  elif type == 'l2':
    return L2Loss()
  elif type == 'mape':
    return MAPELoss()
  elif type == 'smape':
    return SMAPELoss()
  elif type == 'ssim':
    return SSIMLoss(num_channels=num_channels)
  elif type == 'msssim':
    return MSSSIMLoss(num_channels=num_channels, weights=cfg.msssim_weights)
  elif type == 'l1_msssim':
    # [Zhao et al., 2018, "Loss Functions for Image Restoration with Neural Networks"]
    msssim_loss = MSSSIMLoss(num_channels=num_channels, weights=cfg.msssim_weights)
    return MixLoss([L1Loss(), msssim_loss], [0.16, 0.84])
  elif type == 'l1_grad':
    return MixLoss([L1Loss(), GradientLoss()], [0.5, 0.5])
  else:
    error('invalid loss function')

# L1 loss (seems to be faster than the built-in L1Loss)
class L1Loss(nn.Module):
  def forward(self, output, target):
    return torch.abs(output - target).mean()

# L2 (MSE) loss
class L2Loss(nn.Module):
  def forward(self, output, target):
    return ((output - target) ** 2).mean()

# MAPE (relative L1) loss
class MAPELoss(nn.Module):
  def forward(self, output, target):
    return (torch.abs(output - target) / (torch.abs(target) + 1e-2)).mean()

# SMAPE (symmetric MAPE) loss
class SMAPELoss(nn.Module):
  def forward(self, output, target):
    # Detach the denominator to improve stability
    den = torch.clamp(torch.abs(output.detach()) + torch.abs(target.detach()), min=1e-4)
    return (torch.abs(output - target) / den).mean()

# SSIM loss
class SSIMLoss(nn.Module):
  def __init__(self, num_channels=3):
    super(SSIMLoss, self).__init__()
    self.ssim = SSIM(data_range=1., channel=num_channels)

  def forward(self, output, target):
    with torch.autocast('cuda', enabled=False):
      return 1. - self.ssim(output.float(), target.float())

# MS-SSIM loss
class MSSSIMLoss(nn.Module):
  def __init__(self, num_channels=3, weights=None):
    super(MSSSIMLoss, self).__init__()
    self.msssim = MS_SSIM(data_range=1., channel=num_channels, weights=weights)

  def forward(self, output, target):
    with torch.autocast('cuda', enabled=False):
      return 1. - self.msssim(output.float(), target.float())

# Gradient loss
class GradientLoss(nn.Module):
  def forward(self, output, target):
    return torch.abs(tensor_gradient(output) - tensor_gradient(target)).mean()

# Mix loss
class MixLoss(nn.Module):
  def __init__(self, losses, weights):
    super(MixLoss, self).__init__()
    self.losses  = nn.Sequential(*losses)
    self.weights = weights

  def forward(self, output, target):
    return sum([l(output, target) * w for l, w in zip(self.losses, self.weights)])

# Spatial loss wrapper
class SpatialLoss(nn.Module):
  def __init__(self, loss_fn, main_aov, transfer_fn):
    super().__init__()
    self.loss_fn = loss_fn
    self.main_aov = main_aov
    self.transfer_fn = transfer_fn

  def forward(self, output, target):
    loss = self.loss_fn(self.transfer_fn(output[self.main_aov]),
                        self.transfer_fn(target[self.main_aov]))
    return loss, {'spatial': loss.detach()}

# Gaussian low-pass filter with zero padding, which is not normalized: dividing by the filtered
# weights of the pixels gives the mean over the taps with their weights inside the image.
def gaussian_low_pass(input, window):
  C = input.shape[1]
  radius = window.numel() // 2
  with torch.autocast('cuda', enabled=False):
    # Separable filter
    output = F.conv2d(input.float(), window.view(1, 1, 1, -1).expand(C, -1, -1, -1),
                      padding=(0, radius), groups=C)
    return F.conv2d(output, window.view(1, 1, -1, 1).expand(C, -1, -1, -1),
                    padding=(radius, 0), groups=C)

# Smooth L1 normalizes the Huber penalty to keep the unit slope of L1 in the linear tails.
def temporal_low_penalty(residual):
  # Broadcast a scalar to avoid keeping a full zero target for every frame.
  zero = residual.new_zeros(()).expand_as(residual)
  return F.smooth_l1_loss(residual, zero, beta=0.003, reduction='none')

# Total: spatial + weighted temporal and low-band temporal, both ramped up with the history age +
# weighted disocclusion L1 + weighted history-gate BCE.
# The history is masked with the disocclusion mask of the target (docb) whenever it has one, and otherwise
# with masks computed from the depth of the target.
class SpatialTemporalLoss(nn.Module):
  def __init__(self, spatial_loss_fn, main_aov, transfer_fn, num_timesteps):
    super(SpatialTemporalLoss, self).__init__()
    self.spatial_loss_fn = spatial_loss_fn
    self.main_aov        = main_aov
    self.transfer_fn     = transfer_fn
    self.num_timesteps   = num_timesteps

    # Length of the ramp of the temporal losses over the history age, in frames: at most half of the
    # training sequence
    self.temporal_age_ramp = min(num_timesteps // 2, 8)

    # Window of the low-band temporal loss: averages white noise like a 16x16 pixel block
    temporal_low_sigma = 4.5
    temporal_low_radius = math.ceil(3. * temporal_low_sigma)
    offset = torch.arange(-temporal_low_radius, temporal_low_radius + 1, dtype=torch.float32)
    window = torch.exp(-offset ** 2 / (2. * temporal_low_sigma ** 2))
    self.register_buffer('temporal_low_window', window / window.sum(), persistent=False)

    # Used only when the target has no disocclusion mask: the depth separation thresholds of the masks
    # computed from its depth instead, the strict threshold of the disocclusion masks for the
    # disocclusion loss, and a loose one for the history gate loss, which rejects only history that is
    # certainly invalid
    self.register_buffer('target_disocclusion_thresholds', torch.tensor([DISOCCLUSION_THRESHOLD, 0.25]),
                         persistent=False)

  # The history age is the per-pixel state of the loss: pass None with the first frame of a sequence
  # and the returned age with every later one.
  @torch._dynamo.disable(recursive=False) # FIXME: workaround for slowdown with torch.compile
  def forward(self, output, target, prev_output, prev_target, history_age):
    # Spatial loss
    output_main = self.transfer_fn(output[self.main_aov])
    target_main = self.transfer_fn(target[self.main_aov])
    spatial_loss = self.spatial_loss_fn(output_main, target_main)
    loss = spatial_loss
    loss_parts = {'spatial': spatial_loss.detach()}

    if prev_output is None or prev_target is None:
      # The first frame has no history
      history_age = torch.zeros_like(output_main[:, :1], dtype=torch.float32)
    else:
      dilated_motion = output['dilated_motion']

      # Reference validity of the history
      if 'docb' in target:
        # The mask of the target is filtered like its color, which leaves the pixels around a disoccluded
        # area partly valid: it is min-dilated, so a pixel is as valid as the least valid of its
        # neighbors. It is the mask of the whole image: the pixels that were outside the tile in the
        # previous frame have no history either, but their neighbors do. The history gate loss uses it
        # too.
        prev_in_tile = warp(torch.ones_like(target['docb']), dilated_motion, mode='nearest',
                            padding_mode='zeros')
        history_validity      = dilate(target['docb'].float(), mode='min') * prev_in_tile
        history_gate_validity = history_validity
      else:
        # Without the mask of the target, its depth is tested like the model tests that of the input,
        # with the strict threshold for the disocclusion loss and the loose one for the history gate
        # loss
        target_depth       = target['z'].float()
        prev_target_depth  = prev_target['z'].float()
        target_depth_delta = target['mvzb'][:, 2:3] # linear depth delta of the 2.5D motion vector
        validity = get_disocclusion_mask(target_depth, target_depth_delta,
                                         dilate(prev_target_depth, mode='min'), dilated_motion,
                                         threshold=self.target_disocclusion_thresholds)
        history_validity      = validity[:, 0:1]
        history_gate_validity = validity[:, 1:2]

      # History age: the number of frames that the history of a pixel has been valid for, up to the
      # length of the ramp of the temporal losses. The validity scales it, so invalid history starts
      # over and partly valid history loses a part of its age in every frame.
      with torch.no_grad():
        history_age = warp(history_age, dilated_motion, mode='bilinear', padding_mode='zeros')
        history_age = (history_age.clamp(max=self.temporal_age_ramp - 1.) + 1.) * history_validity

      # Temporal loss
      temporal_loss_weight = 2.
      prev_output_main = warp(prev_output[self.main_aov], dilated_motion)
      prev_target_main = warp(prev_target[self.main_aov], dilated_motion)
      prev_output_main = self.transfer_fn(prev_output_main)
      prev_target_main = self.transfer_fn(prev_target_main)
      dt_output_main = output_main - prev_output_main
      dt_target_main = target_main - prev_target_main
      residual = dt_output_main - dt_target_main

      # Both temporal terms weight the residual by the history age, ramping up over its first frames.
      # Young history is still converging: charging its change in full makes the model hold on to
      # its first noisy estimates, which slows down the recovery after a disocclusion.
      temporal_weight = history_age / self.temporal_age_ramp
      residual = residual * temporal_weight
      temporal_loss = torch.abs(residual).mean()

      # Low-pass filter the signed residual so neighboring noise cancels and coherent flicker remains.
      # Apply the Huber penalty to the weighted mean, then charge each pixel with its own weight.
      temporal_low_loss_weight = 32.
      temporal_low = gaussian_low_pass(residual, self.temporal_low_window) / \
                     gaussian_low_pass(temporal_weight, self.temporal_low_window).clamp_min(1e-6)
      temporal_low_loss = (temporal_low_penalty(temporal_low) * temporal_weight).mean()

      # Disocclusion loss
      disocclusion_loss_weight = 3.
      disocclusion = 1. - history_validity # convert to 0: valid, 1: disoccluded
      # Fuse channel averaging into the weight to avoid a divide/multiply round trip.
      weighted_disocclusion_loss = \
        (torch.abs(output_main - target_main) * disocclusion).sum() / (disocclusion.sum() + 1e-7) \
        * (disocclusion_loss_weight / output_main.shape[1])

      loss = spatial_loss + \
             temporal_loss * temporal_loss_weight + \
             temporal_low_loss * temporal_low_loss_weight + \
             weighted_disocclusion_loss
      loss_parts['temporal']     = temporal_loss.detach()
      loss_parts['temporal_low'] = temporal_low_loss.detach()
      loss_parts['disocclusion'] = weighted_disocclusion_loss.detach() / disocclusion_loss_weight

      # History gate loss
      history_gate_loss_weight = 0.01
      # Reject history only where the mask of the history gate loss has no valid support.
      # Even partially valid history is left unsupervised by this term.
      reject_history = (history_gate_validity == 0.).float()
      with torch.autocast('cuda', enabled=False):
        # BCE target zero: softplus keeps a strong gradient even when the gate is saturated open.
        history_gate_loss_map = F.softplus(output['history_gate_logit'].float())
        # Pool masked pixels across the batch; empty masks contribute zero.
        history_gate_loss = (history_gate_loss_map * reject_history).sum() / \
                            reject_history.sum().clamp_min(1.)
      loss = loss + history_gate_loss * history_gate_loss_weight
      loss_parts['history_gate'] = history_gate_loss.detach()

    return loss, loss_parts, history_age
