## Copyright 2018 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import math
import torch

from util import *

HDR_Y_MAX = 65504. # maximum HDR value

# Computes the luminance of an RGB color
def luminance(r, g, b):
  return 0.212671 * r + 0.715160 * g + 0.072169 * b

## -----------------------------------------------------------------------------
## Transfer function
## -----------------------------------------------------------------------------

# Returns the forward and inverse transfer functions
def get_transfer_function(cfg):
  type = cfg.transfer
  if type == 'linear':
    return linear_forward, linear_inverse
  elif type == 'srgb':
    return srgb_forward, srgb_inverse
  elif type == 'pu':
    return pu_norm_forward, pu_norm_inverse
  elif type == 'log':
    return log_norm_forward, log_norm_inverse
  else:
    error('invalid transfer function')

## -----------------------------------------------------------------------------
## Transfer function: Linear
## -----------------------------------------------------------------------------

def linear_forward(y):
  return y

def linear_inverse(x):
  return x

## -----------------------------------------------------------------------------
## Transfer function: sRGB
## -----------------------------------------------------------------------------

SRGB_A  =  12.92
SRGB_B  =  1.055
SRGB_C  =  1./2.4
SRGB_D  = -0.055
SRGB_Y0 =  0.0031308
SRGB_X0 =  0.04045

def srgb_forward(y):
  return torch.where(y <= SRGB_Y0,
                     SRGB_A * y,
                     SRGB_B * torch.pow(torch.clamp(y, min=SRGB_Y0), SRGB_C) + SRGB_D)

def srgb_inverse(x):
  return torch.where(x <= SRGB_X0,
                     x / SRGB_A,
                     torch.pow((torch.clamp(x, min=SRGB_X0) - SRGB_D) / SRGB_B, 1./SRGB_C))

## -----------------------------------------------------------------------------
## Transfer function: PU
## -----------------------------------------------------------------------------

# Fit of PU2 curve normalized at 100 cd/m^2
# [Aydin et al., 2008, "Extending Quality Metrics to Full Luminance Range Images"]
PU_A  =  1.41283765e+03
PU_B  =  1.64593172e+00
PU_C  =  4.31384981e-01
PU_D  = -2.94139609e-03
PU_E  =  1.92653254e-01
PU_F  =  6.26026094e-03
PU_G  =  9.98620152e-01
PU_Y0 =  1.57945760e-06
PU_Y1 =  3.22087631e-02
PU_X0 =  2.23151711e-03
PU_X1 =  3.70974749e-01

def pu_forward(y):
  return torch.where(y <= PU_Y0,
                     PU_A * y,
                     torch.where(y <= PU_Y1,
                                 PU_B * torch.pow(torch.clamp(y, min=PU_Y0),  PU_C) + PU_D,
                                 PU_E * torch.log(torch.clamp(y, min=PU_Y1) + PU_F) + PU_G))

def pu_inverse(x):
  return torch.where(x <= PU_X0,
                     x / PU_A,
                     torch.where(x <= PU_X1,
                                 torch.pow((torch.clamp(x, min=PU_X0) - PU_D) / PU_B, 1./PU_C),
                                 torch.exp((torch.clamp(x, min=PU_X1) - PU_G) / PU_E) - PU_F))

PU_NORM_SCALE = 1. / pu_forward(torch.tensor(HDR_Y_MAX)).item()

def pu_norm_forward(y):
  return pu_forward(y) * PU_NORM_SCALE

def pu_norm_inverse(x):
  return pu_inverse(x / PU_NORM_SCALE)

## -----------------------------------------------------------------------------
## Transfer function: Log
## -----------------------------------------------------------------------------

def log_forward(y):
  return torch.log(y + 1.)

def log_inverse(x):
  return torch.exp(x) - 1.

LOG_NORM_SCALE = 1. / log_forward(torch.tensor(HDR_Y_MAX)).item()

def log_norm_forward(y):
  return log_forward(y) * LOG_NORM_SCALE

def log_norm_inverse(x):
  return log_inverse(x / LOG_NORM_SCALE)

## -----------------------------------------------------------------------------
## Autoexposure
## -----------------------------------------------------------------------------

# Computes an autoexposure value for a CHW tensor image, falling back when no valid
# estimate can be made (e.g. for a black image). A None fallback defaults to 1.
def autoexposure(image, fallback=None):
  if fallback is None:
    fallback = 1.

  maxBinSize = 16 # downsampling amount
  key = 0.18
  eps = 1e-8

  # Compute the luminance of each pixel
  r = image[0]
  g = image[1]
  b = image[2]
  L = luminance(r, g, b)

  # Downsample the image to minimize sensitivity to noise
  H, W = L.shape # original height, width
  numBinsH = (H + maxBinSize - 1) // maxBinSize # downsampled height
  numBinsW = (W + maxBinSize - 1) // maxBinSize # downsampled width

  # Returns the indices of the pixels of each bin along an axis, padded to the maximum bin size,
  # and which of them are in the bin
  def get_bin_indices(size, numBins):
    i     = torch.arange(numBins, device=L.device)
    begin = (i     * size // numBins)[:, None]
    end   = ((i+1) * size // numBins)[:, None]
    index = begin + torch.arange(maxBinSize, device=L.device)
    return index.clamp(max=size-1), index < end

  # Average the pixels of all bins at once: [numBinsH, maxBinSize, numBinsW, maxBinSize]
  indexH, validH = get_bin_indices(H, numBinsH)
  indexW, validW = get_bin_indices(W, numBinsW)
  valid = validH[:, :, None, None] & validW[None, None, :, :]
  L = L[indexH[:, :, None, None], indexW[None, None, :, :]]
  L = torch.where(valid, L, 0.).sum(dim=(1, 3)) / valid.sum(dim=(1, 3))

  # Keep only values greater than epsilon
  L = L[L > eps]
  if L.numel() == 0:
    return fallback

  # Compute the exposure value
  exposure = float(key / torch.exp2(torch.log2(L).mean()))
  return exposure if math.isfinite(exposure) and exposure > 0. else fallback

# Smooths the autoexposure value over time, given that of the previous frame (None if there is none
# yet). The inverse of the exposure is averaged: it is proportional to the brightness, so near-black
# frames do not dominate the average with enormous exposures.
def smooth_autoexposure(exposure, prev_exposure):
  if prev_exposure is None:
    return exposure
  return 1. / (0.95 / prev_exposure + 0.05 / exposure)

## -----------------------------------------------------------------------------
## Tonemapping
## -----------------------------------------------------------------------------

# Filmic tonemapping operator
# [Hable, 2010, "Uncharted 2: HDR Lighting"]
def tonemap(x):
  A = 0.22
  B = 0.30
  C = 0.10
  D = 0.20
  E = 0.01
  F = 0.30
  W = 11.2
  scale = 1.758141 # exposure bias to match 18% middle gray

  def eval(x):
    return ((x*(A*x+C*B)+D*E)/(x*(A*x+B)+D*F))-E/F

  return torch.clamp(eval(x * scale) / eval(W), max=1.)

# Reinhard tonemapping operator
def reinhard(x):
  return x / (x + 1.)

def reinhard_srgb(x):
  return srgb_forward(reinhard(x))
