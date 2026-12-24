#!/usr/bin/env python3

## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import torch

from filtering import *

## -----------------------------------------------------------------------------
## Depth
## -----------------------------------------------------------------------------

# The depth AOV is linear depth, which does not need the clipping planes. The sky has a very large or
# infinite depth, and loading replaces infinite depth with the largest finite value, like depth that is
# not positive, which is invalid.

# Computes the slope of the depth, an input of the network: the relative difference of the linear depth
# from the dilated linear depth (the minimum of its 3x3 neighborhood), which is in [0, 1] and needs no
# depth scale. On a surface it grows with the slope of the depth, and behind a silhouette it is the
# separation from the surface in front. Like the depth separation that the disocclusion mask tests, it
# is a relative depth difference.
@torch.autocast('cuda', enabled=False)
def get_depth_slope(
  depth: Tensor,         # (N, 1, H, W) with non-dilated linear depth values
  dilated_depth: Tensor, # (N, 1, H, W) with dilated linear depth values
) -> Tensor:             # (N, 1, H, W) with values in [0, 1]
  # Clamp depth values to avoid infinity
  max_depth     = torch.finfo(torch.float).max
  depth         = torch.clamp(depth.float(),         max=max_depth)
  dilated_depth = torch.clamp(dilated_depth.float(), max=max_depth)

  # The padding of an image has zero depth, and no slope
  return (depth - dilated_depth) / depth.clamp_min(torch.finfo(torch.float).tiny)

# Depth separation threshold of the disocclusion masks: history is valid where the depth has changed by
# a smaller fraction of the previous depth
DISOCCLUSION_THRESHOLD = 0.0125

# Computes a disocclusion mask from the linear depth of the current frame, the dilated linear depth
# of the previous frame (the minimum of each 3x3 neighborhood) and the motion vectors
# Returns: 0 = fully disoccluded, 1 = fully valid
@torch.autocast('cuda', enabled=False)
def get_disocclusion_mask(
  depth: Tensor,                                      # (N, 1, H, W) with non-dilated linear depth values
  depth_delta: Tensor,                                # (N, 1, H, W) with non-dilated linear depth delta values
  prev_dilated_depth: Tensor,                         # (N, 1, H, W) with dilated linear depth values
  dilated_motion: Tensor,                             # (N, 2, H, W) with dilated motion vectors in pixels
  jitter_offset: Tensor = None,                       # (N, 2, H, W) with [x, y] values in [-0.5..0.5]
  prev_jitter_offset: Tensor = None,                  # (N, 2, H, W) with [x, y] values in [-0.5..0.5]
  input_size: Tensor = None,                          # (N, 2) with [H, W] sizes for padded inputs
  threshold: float | Tensor = DISOCCLUSION_THRESHOLD, # depth separation threshold, or a 1D tensor of them
) -> Tensor:                                          # (N, C, H, W) with values in [0, 1], a channel per threshold
  # Transform the depth for the current frame into the previous frame's view space and dilate it
  depth = dilate(depth.float() + depth_delta.float(), mode='min', input_size=input_size)

  # Clamp depth values to avoid infinity
  max_depth          = torch.finfo(torch.float).max
  depth              = torch.clamp(depth,                      max=max_depth)
  prev_dilated_depth = torch.clamp(prev_dilated_depth.float(), max=max_depth)

  # If the buffers are jittered, align them by adjusting the motion vectors
  dilated_motion = dilated_motion[:, :2] # ignore the z component if present
  if jitter_offset is not None and prev_jitter_offset is not None:
    dilated_motion = dilated_motion + (prev_jitter_offset - jitter_offset)

  # With several thresholds, the depth is compared with each in a channel of its own
  if torch.is_tensor(threshold) and threshold.dim() > 0:
    prev_dilated_depth = prev_dilated_depth.expand(-1, threshold.numel(), -1, -1)
    threshold = threshold.view(1, -1, 1, 1)

  # Compute the relative depth difference between the current frame and the warped previous frame
  def compare_depth(d):
    result = torch.abs((depth - d) / d.clamp_min(1e-7))
    return (result < threshold).float()
    #return ((depth - d).abs() < d * threshold).float()

  return warp(prev_dilated_depth, dilated_motion, mode='bilinear',
              input_size=input_size,
              resolve=compare_depth, resolve_invalid_value=0.)