#!/usr/bin/env python3

## Copyright 2025 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F
from torch import Tensor

# Samples the input tensor using the specified unnormalized coordinate tensors with
# pixel centers at 0.5
def sample2d(
  input: Tensor,                # (N, C, H, W)
  x: Tensor,                    # (N, H, W)
  y: Tensor,                    # (N, H, W)
  mode: str = 'nearest',        # 'nearest', 'bilinear'
  padding_mode: str = 'border', # 'zeros', 'border', 'reflection'
  input_size: Tensor = None     # (N, 2) with [H, W] sizes for padded inputs
) -> Tensor:                    # (N, C, H, W)
  H, W = input.shape[2:4]
  if input_size is not None:
    if mode == 'nearest' and padding_mode == 'border':
      x = x.clamp(max=(input_size[:, 1].view(-1, 1, 1) - 0.5))
      y = y.clamp(max=(input_size[:, 0].view(-1, 1, 1) - 0.5))
    elif padding_mode != 'zeros':
      raise ValueError('input_size is not supported in specified mode')

  u = (x / W) * 2 - 1
  v = (y / H) * 2 - 1
  uv = torch.stack((u, v), dim=-1)

  return F.grid_sample(input,
                       uv,
                       mode=mode,
                       padding_mode=padding_mode,
                       align_corners=False)

# Computes the filter tap offsets and weights for the given fractional coordinates fx, fy
def _get_filter_taps(fx, fy, weights_func):
  wx = weights_func(fx)
  wy = weights_func(fy)

  kx = len(wx)
  ky = len(wy)

  taps = []

  for iy in range(ky):
    oy = iy - (ky-1)//2
    for ix in range(kx):
      ox = ix - (kx-1)//2
      weight = wx[ix] * wy[iy]
      taps.append((ox, oy, weight))

  return taps

# Computes linear interpolation weights
def _get_linear_weights(t):
  w0 = 1. - t
  w1 = t
  return [w0, w1]

# Computes Catmull-Rom interpolation weights
def _get_catmull_rom_weights(t):
  t2 = t * t
  t3 = t2 * t

  # w0 = -0.5 * t3 + t2 - 0.5 * t
  # w1 = 1.5 * t3 - 2.5 * t2 + 1.0
  # w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
  # w3 = 0.5 * t3 - 0.5 * t2

  w0 = t * (-0.5 + t * (1.0 - 0.5 * t))
  w1 = 1.0 + t * t * (-2.5 + 1.5 * t)
  w2 = t * (0.5 + t * (2.0 - 1.5 * t))
  w3 = t * t * (-0.5 + 0.5 * t)

  return [w0, w1, w2, w3]

# Warps the input tensor according to the specified motion vector tensor
@torch.autocast('cuda', enabled=False)
def warp(
  input: Tensor,                   # (N, C, H, W)
  motion: Tensor,                  # (N, 2, H, W) with [x, y] unnormalized vectors
  mode: str = 'catmull_rom_clamp', # 'nearest', 'bilinear', 'catmull_rom', 'catmull_rom_clamp'
  padding_mode: str = 'border',    # 'zeros', 'border', 'reflection'
  input_size: Tensor = None,       # (N, 2) with [H, W] sizes for padded inputs
  resolve = None,                  # optional function to resolve each tap before filtering
  resolve_invalid_value: float | None = None # value for out-of-bounds taps when using resolve
) -> Tensor:                       # (N, C, H, W)
  device = motion.device
  _, _, H, W = input.shape

  # Convert the inputs to float32
  dtype  = input.dtype
  input  = input.to(torch.float32)
  motion = motion.to(torch.float32)

  # Compute the sample coordinates with pixel centers at integers
  x = torch.arange(W, dtype=torch.float32, device=device)
  y = torch.arange(H, dtype=torch.float32, device=device)
  y, x = torch.meshgrid(y, x, indexing='ij') # (H, W)

  x = x + motion[:, 0] # (N, H, W)
  y = y + motion[:, 1] # (N, H, W)

  # Compute the sampled output
  if mode in {'nearest', 'bilinear'} and resolve is None:
    # Convert x, y coords to pixel centers at 0.5
    output = sample2d(input, x + 0.5, y + 0.5, mode=mode, padding_mode=padding_mode, input_size=input_size)
  else:
    if mode == 'bilinear':
      get_weights = _get_linear_weights
    elif mode in {'catmull_rom', 'catmull_rom_clamp'}:
      get_weights = _get_catmull_rom_weights
    else:
      raise ValueError('unsupported warp mode')

    if resolve is not None and resolve_invalid_value is not None:
      resolve_invalid_value = input.new_tensor(resolve_invalid_value)
      if input_size is not None:
        xdim = input_size[:, 1].view(-1, 1, 1) # (N, H, W)
        ydim = input_size[:, 0].view(-1, 1, 1) # (N, H, W)
      else:
        xdim = W
        ydim = H

    x0 = x.floor()
    y0 = y.floor()
    fx = x - x0
    fy = y - y0
    x0 += 0.5 # convert to pixel centers at 0.5
    y0 += 0.5

    output = torch.zeros_like(input)
    min_tap = None
    max_tap = None

    for ox, oy, weight in _get_filter_taps(fx, fy, get_weights):
      xi = x0 + ox
      yi = y0 + oy

      if resolve is None:
        tap = sample2d(input, xi, yi, padding_mode=padding_mode, input_size=input_size)
      elif resolve_invalid_value is None:
        tap = resolve(sample2d(input, xi, yi, padding_mode=padding_mode, input_size=input_size))
      else:
        tap = resolve(sample2d(input, xi, yi))
        # Set out-of-bounds taps to resolve_invalid_value
        valid_mask = (xi >= 0) & (xi < xdim) & (yi >= 0) & (yi < ydim) # (N, H, W)
        tap = torch.where(valid_mask.unsqueeze(1), tap, resolve_invalid_value)

      # Deringing
      if mode == 'catmull_rom_clamp':
        if ox in {0, 1} and oy in {0, 1}:
          min_tap = tap if min_tap is None else min_tap.min(tap)
          max_tap = tap if max_tap is None else max_tap.max(tap)

      output += tap * weight.unsqueeze(1)

    if mode == 'catmull_rom_clamp':
      output = output.clamp(min=min_tap, max=max_tap)
    else:
      output = output.clamp(min=0)

  return output.to(dtype)

# Adjoint of warp implemented via scattering
# Crude bilinear sampling is used for scattering, where the samples aren't weighted but are
# discarded if their weight is below weight_threshold. Conflicting scatters are reduced using
# the specified reduction mode, and the output is initialized with the identity value.
@torch.autocast('cuda', enabled=False)
def warp_scatter(
  input: Tensor,                 # (N, C, H, W)
  motion: Tensor,                # (N, 2, H, W) with [x, y] unnormalized vectors
  reduce: str,                   # 'sum', 'mean', 'amax', 'amin', 'prod'
  identity_value: float,         # identity value with respect to the reduction
  input_size: Tensor = None,     # (N, 2) with [H, W] sizes for padded inputs
  weight_threshold: float = 1e-3 # sample discard weight threshold
) -> Tensor:                     # (N, C, H, W)
  device = motion.device
  N, C, H, W = input.shape

  # Convert the inputs to float32
  dtype  = input.dtype
  input  = input.to(torch.float32)
  motion = motion.to(torch.float32)

  # Compute the sample coordinates
  x = torch.arange(W, dtype=torch.float32, device=device)
  y = torch.arange(H, dtype=torch.float32, device=device)
  y, x = torch.meshgrid(y, x, indexing='ij') # (H, W)

  if input_size is not None:
    xdim = input_size[:, 1].view(-1, 1, 1) # (N, H, W)
    ydim = input_size[:, 0].view(-1, 1, 1) # (N, H, W)
    input_mask = (x < xdim) & (y < ydim)
  else:
    xdim = W
    ydim = H

  x = x + motion[:, 0] # (N, H, W)
  y = y + motion[:, 1] # (N, H, W)

  x0 = x.floor()
  y0 = y.floor()
  fx = x - x0
  fy = y - y0
  x0 = x0.to(torch.int32)
  y0 = y0.to(torch.int32)

  # We need to flatten the input/output spatial dimensions for scatter_reduce
  S = H * W
  input  = input.view(N, C, S)
  output = torch.full_like(input, identity_value)
  identity_value = input.new_tensor(identity_value)

  # Scatter the samples
  for ox, oy, weight in _get_filter_taps(fx, fy, _get_linear_weights):
    xi = x0 + ox # (N, H, W)
    yi = y0 + oy # (N, H, W)

    # Compute clamped linear indices, avoiding out-of-bounds accesses
    index = yi.clamp(0, H - 1) * W + xi.clamp(0, W - 1) # (N, H, W)
    index = index.view(N, S) # (N, S)
    index = index.unsqueeze(1).expand(N, C, S) # (N, C, S)

    # Mask out-of-bounds and weight > threshold scatters
    mask = (weight > weight_threshold) \
            & (xi >= 0) & (xi < xdim) \
            & (yi >= 0) & (yi < ydim) # (N, H, W)

    if input_size is not None:
      mask = mask & input_mask

    mask = mask.view(N, 1, S).expand(N, C, S) # (N, C, S)
    input_masked = torch.where(mask, input, identity_value)

    # Scatter with reduction
    output.scatter_reduce_(dim=2, index=index, src=input_masked, reduce=reduce, include_self=True)

  # Convert output to original shape and dtype
  return output.view(N, C, H, W).to(dtype)

# Min/max-dilates a tensor, optionally guided by another tensor (e.g. depth)
@torch.autocast('cuda', enabled=False)
def dilate(
  input: Tensor,                     # (N, C, H, W) input tensor to be dilated
  guide: Tensor = None,              # (N, 1, H, W) with values to guide the dilation
  mode: str = 'max',                 # 'min' or 'max'
  input_size: Tensor = None,         # (N, 2) with [H, W] sizes for padded inputs
) -> Tensor | tuple[Tensor, Tensor]: # dilated guide and input tensors
  if guide is None:
    # The input is the guide as well
    guide = input
    input = None

  N, C, H, W = guide.shape
  if C != 1:
    raise ValueError('guide tensor must have 1 channel')

  if mode not in {'min', 'max'}:
    raise ValueError('unsupported dilation mode')

  # Convert the inputs to float32 (dtypes of all grid_sample args must match)
  guide_dtype = guide.dtype
  guide = guide.to(torch.float32)
  if input is not None:
    input_dtype = input.dtype
    input = input.to(torch.float32)

  # Compute the sample coordinates
  x = torch.arange(W, dtype=torch.float32, device=guide.device) + 0.5
  y = torch.arange(H, dtype=torch.float32, device=guide.device) + 0.5
  y, x = torch.meshgrid(y, x, indexing='ij') # (H, W)

  x = x.unsqueeze(0).expand(N, -1, -1) # (N, H, W)
  y = y.unsqueeze(0).expand(N, -1, -1) # (N, H, W)

  # Find the min/max guide value around the target pixel
  minmax_value = sample2d(guide, x, y, input_size=input_size)

  minmax_x = x
  minmax_y = y

  for j, i in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
    xi = x + i
    yj = y + j

    value = sample2d(guide, xi, yj, input_size=input_size)
    if mode == 'max':
      mask = value > minmax_value
    elif mode == 'min':
      mask = value < minmax_value
    minmax_value = torch.where(mask, value, minmax_value)
    minmax_x = torch.where(mask.squeeze(1), xi, minmax_x)
    minmax_y = torch.where(mask.squeeze(1), yj, minmax_y)

  # Dilate the input tensor
  output_guide = minmax_value
  if input is not None:
    output = sample2d(input, minmax_x, minmax_y, input_size=input_size)

  if input_size is not None:
    # Keep the original undilated values outside the cropped region
    valid_mask = (x < input_size[:, 1].view(-1, 1, 1)) & \
                 (y < input_size[:, 0].view(-1, 1, 1)) # (N, H, W)
    valid_mask = valid_mask.unsqueeze(1) # (N, 1, H, W)
    output_guide = torch.where(valid_mask, output_guide, guide)
    if input is not None:
      output = torch.where(valid_mask, output, input)

  # Convert the outputs to the original dtypes
  output_guide = output_guide.to(guide_dtype)
  if input is not None:
    output = output.to(input_dtype)

  if input is not None:
    return output, output_guide
  else:
    return output_guide

# Returns A->C motion vectors by composing A->B and B->C motion vectors
@torch.autocast('cuda', enabled=False)
def compose_motion(
  motion_ab: Tensor,         # (N, 2, H, W) with [x, y] unnormalized vectors
  motion_bc: Tensor,         # (N, 2, H, W) with [x, y] unnormalized vectors
  input_size: Tensor = None, # (N, 2) with [H, W] sizes for padded inputs
) -> Tensor:                 # (N, 2, H, W)
  return motion_ab + warp(motion_bc, motion_ab, mode='nearest', padding_mode='border',
                          input_size=input_size)

# Returns the sample coords for resampling and unjittering, and the inverse scale factor
# The sample coords are in unnormalized pixel space with pixel centers at 0.5
def _get_resample_unjitter2d_coords(
  input: Tensor,                      # (N, C, H, W)
  jitter_offset: Tensor = None,       # (N, 2, H, W) with [x, y] values in [-0.5..0.5]
  input_size: Tensor = None,          # (N, 2) with [H, W] sizes for padded inputs
  output_size: tuple[int, int] = None # H, W
) -> tuple[Tensor,                    # x: (N, H, W)
           Tensor,                    # y: (N, H, W)
           Tensor]:                   # inv_scale: (N, 2) with [H, W] inverse scale factors
  device = input.device

  N, _, IH, IW = input.shape
  if output_size is None:
    OH, OW = IH, IW
  else:
    OH, OW = output_size

  if input_size is None:
    inv_scale = torch.tensor([[IH / OH, IW / OW]], dtype=torch.float32, device=device)
  else:
    inv_scale = input_size.to(torch.float32) / torch.tensor([[OH, OW]], dtype=torch.float32,
                                                             device=device)
  inv_scale = inv_scale.expand(N, -1).view(-1, 2, 1, 1) # (N, 2, 1, 1)

  # Compute the sample coordinates with pixel centers at 0.5
  x = torch.arange(OW, dtype=torch.float32, device=device) + 0.5
  y = torch.arange(OH, dtype=torch.float32, device=device) + 0.5
  y, x = torch.meshgrid(y, x, indexing='ij') # (H, W)

  x = x * inv_scale[:, 1] # (N, H, W)
  y = y * inv_scale[:, 0] # (N, H, W)

  # Unjitter
  if jitter_offset is not None:
    x = x + jitter_offset[:, 0] # (N, H, W)
    y = y + jitter_offset[:, 1] # (N, H, W)

  return x, y, inv_scale

# Resamples and unjitters an input tensor with nearest neighbor sampling, using the provided jitter
# offset tensor, and also returns a tensor with fractional sample coordinates (pixel centers at 0.5!)
@torch.autocast('cuda', enabled=False)
def nearest_resample_unjitter2d(
  input: Tensor,                       # (N, C, H, W)
  jitter_offset: Tensor = None,        # (N, 2, H, W) with [x, y] values in [-0.5..0.5]
  input_size: Tensor = None,           # (N, 2) with [H, W] sizes for padded inputs
  output_size: tuple[int, int] = None, # H, W
  scale_xy: bool = False               # scale [x, y] values (e.g. motion) by the resample factor
) -> tuple[Tensor,                     # output: (N, C, H, W)
           Tensor]:                    # fractional sample coords: (N, 2, H, W) with [x, y] in [0..1]
  x, y, inv_scale = _get_resample_unjitter2d_coords(input, jitter_offset, input_size, output_size)

  x0 = x.floor()
  y0 = y.floor()
  fx = x - x0
  fy = y - y0
  x0 += 0.5 # convert to pixel centers at 0.5
  y0 += 0.5

  output = sample2d(input.to(torch.float32), x0, y0, input_size=input_size) # dtypes of all args must match
  f = torch.stack((fx, fy), dim=1) # (N, 2, H, W)

  if scale_xy:
    output /= inv_scale.flip(1) # (y, x) -> (x, y)

  return output.to(input.dtype), f.to(input.dtype)

# Resamples and unjitters an input tensor with K*K predicted kernels, using the provided feature
# tensor and jitter offset tensor
def kernel_resample_unjitter2d(
  input: Tensor,                      # (N, C, H, W)
  kernel_feature: Tensor,             # (N, K*K, H, W)
  kernel_size: int,                   # K
  jitter_offset: Tensor = None,       # (N, 2, H, W) with [x, y] values in [-0.5..0.5]
  input_size: Tensor = None,          # (N, 2) with [H, W] sizes for padded inputs
  output_size: tuple[int, int] = None # H, W
) -> Tensor:                          # (N, C, H, W)
  x, y, _ = _get_resample_unjitter2d_coords(input, jitter_offset, input_size, output_size)

  K = kernel_size
  dtype = input.dtype
  input = input.to(torch.float32)
  weights = F.softmax(kernel_feature, dim=1)
  output = torch.zeros((input.shape[0], input.shape[1], x.shape[-2], x.shape[-1]),
                       dtype=torch.float32, device=input.device)

  if K % 2 == 0:
    x0 = (x - 0.5).floor() + 0.5
    y0 = (y - 0.5).floor() + 0.5
  else:
    x0 = x.floor() + 0.5
    y0 = y.floor() + 0.5

  for j in range(K):
    yj = y0 + j - (K-1)//2
    for i in range(K):
      xi = x0 + i - (K-1)//2

      tap = sample2d(input, xi, yj, padding_mode='border', input_size=input_size)
      output += tap * weights[:, j*K+i, None]

  return output.to(dtype)

# Filters an input tensor with K*K predicted kernels, using the provided feature tensor
def kernel_filter2d(
  input: Tensor,          # (N, C, H, W)
  kernel_feature: Tensor, # (N, K*K, H, W)
  kernel_size: int        # K (should be odd)
) -> Tensor:              # (N, C, H, W)
  _, _, H, W = input.shape
  K = kernel_size
  kernel = F.softmax(kernel_feature, dim=1)
  output = torch.zeros_like(input, dtype=torch.float32)
  pad = (K-1)//2
  input = F.pad(input, (pad, pad, pad, pad), mode='replicate')

  for j in range(K):
    for i in range(K):
      output += input[:, :, j:j+H, i:i+W] * kernel[:, j*K+i, None, :, :]

  return output.to(dtype=input.dtype)

# Learned 2x upsampling over the four bilinear neighbors, with border-clamp padding.
def kernel_upsample2d(
  input: Tensor,         # (N, C, H, W)
  kernel_feature: Tensor # (N, 4, 2*H, 2*W)
) -> Tensor:             # (N, C, 2*H, 2*W)
  N, C, H, W = input.shape
  if kernel_feature.shape != (N, 4, 2*H, 2*W):
    raise ValueError('upsampling features must have shape (N, 4, 2*H, 2*W)')
  kernel = F.softmax(kernel_feature, dim=1)
  # align_corners=False maps a fine pixel h to h/2 - 1/4 on the coarse grid.
  # Its lower integer neighbor is floor((h-1)/2), including at the image borders.
  h = (torch.arange(2*H, device=input.device) - 1) // 2
  w = (torch.arange(2*W, device=input.device) - 1) // 2
  output = input.new_zeros(N, C, 2*H, 2*W, dtype=torch.float32)
  for j in range(2):
    for i in range(2):
      tap = input[:, :, (h+j).clamp(0, H-1)[:, None], (w+i).clamp(0, W-1)[None, :]]
      output = output + tap * kernel[:, j*2+i, None]
  return output.to(dtype=input.dtype)

# Blends two tensors using the provided weight tensor
def blend(
  a: Tensor,     # (N, C, H, W)
  b: Tensor,     # (N, C, H, W)
  weight: Tensor # (N, 1, H, W)
) -> Tensor:     # (N, C, H, W)
  return a + weight * (b - a)
