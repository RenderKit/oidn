## Copyright 2018 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import os
import numpy as np
import torch
import OpenImageIO as oiio

from ssim import ssim, ms_ssim
from flip_loss import LDRFLIPLoss
from util import *
import package

## -----------------------------------------------------------------------------
## Image operations
## -----------------------------------------------------------------------------

# Computes gradient for a tensor
def tensor_gradient(input):
  input0 = input[..., :-1, :-1]
  didy   = input[..., 1:,  :-1] - input0
  didx   = input[..., :-1, 1:]  - input0
  return torch.cat((didy, didx), -3)

# Compares two image tensors using the specified error metric
def compare_images(a, b, metric='psnr'):
  if metric == 'mse':
    return ((a - b) ** 2).mean()
  elif metric == 'psnr':
    mse = ((a - b) ** 2).mean()
    return 10 * np.log10(1. / mse.item())
  elif metric == 'ssim':
    return ssim(a, b, data_range=1.)
  elif metric == 'msssim':
    return ms_ssim(a, b, data_range=1.)
  elif metric == 'flip':
    return LDRFLIPLoss()(a, b)
  else:
    raise ValueError('invalid error metric')

## -----------------------------------------------------------------------------
## Image I/O
## -----------------------------------------------------------------------------

# Loads an image and returns the pixels as a float CHW tensor and the number of loaded channels
def load_image(filename, num_channels=None, pad_channels=True, device=None):
  with package.local_path(filename) as path:
    # PFM rows are stored bottom to top: request the flip, which OIIO skips without a configuration
    config = oiio.ImageSpec()
    config.attribute('pnm:pfmflip', 1)
    input = oiio.ImageInput.open(path, config)
    if not input:
      raise RuntimeError('could not open image: "' + filename + '"')
    load_num_channels = min(input.spec().nchannels, 3)
    if num_channels:
      load_num_channels = min(load_num_channels, num_channels)
    image = input.read_image(subimage=0, miplevel=0, chbegin=0, chend=load_num_channels, format=oiio.FLOAT)
    if image is None:
      raise RuntimeError('could not read image')
    input.close()

  image = torch.from_numpy(image.transpose((2, 0, 1))) # reorder from HWC to CHW
  if device:
    image = image.to(device)
  image = torch.nan_to_num(image)

  if num_channels and image.shape[0] < num_channels:
    if pad_channels:
      # Repeat the last channel to fill in the missing channels
      missing = num_channels - image.shape[0]
      image = torch.cat((image, image[-1].repeat(missing, 1, 1)), dim=0)
    else:
      raise RuntimeError('image has fewer channels than expected')

  return image, load_num_channels

# Saves a float CHW tensor image
def save_image(filename, image, num_channels=None):
  if num_channels and num_channels != image.shape[0]:
    if image.shape[0] < num_channels:
      raise RuntimeError('image to save has fewer channels than expected')
    elif num_channels == 1:
      # Compute the average of all channels
      image = image.mean(dim=0, keepdim=True)
    else:
      # Truncate to the specified number of channels
      image = image[:num_channels]

  image = image.cpu().numpy().transpose((1, 2, 0)) # reorder from CHW to HWC

  ext = get_path_ext(filename).lower()
  if ext == 'pfm':
    _save_pfm(filename, image)
  elif ext == 'phm':
    _save_phm(filename, image)
  else:
    output = oiio.ImageOutput.create(filename)
    if not output:
      raise RuntimeError('could not create image: "' + filename + '"')
    format = oiio.FLOAT if ext == 'exr' else oiio.UINT8
    spec = oiio.ImageSpec(image.shape[1], image.shape[0], image.shape[2], format)
    if ext == 'exr':
      spec.attribute('compression', 'piz')
    elif ext == 'png':
      spec.attribute('png:compressionLevel', 3)
    if not output.open(filename, spec):
      raise RuntimeError('could not open image: "' + filename + '"')
    # FIXME: copy is needed for arrays owned by PyTorch for some reason
    if not output.write_image(image.copy()):
      raise RuntimeError('could not save image')
    output.close()

# Saves a float NumPy image in PFM format
def _save_pfm(filename, image):
  with open(filename, 'w') as f:
    num_channels = image.shape[-1]
    if num_channels >= 3:
      f.write('PF\n')
      data = image[..., 0:3]
    elif num_channels == 1:
      f.write('Pf\n')
      data = image[..., 0]
    else:
      f.write('P=\n') # non-standard 2-channel format
      data = image
    data = np.flip(data, 0).astype(np.float32)

    f.write('%d %d\n' % (image.shape[1], image.shape[0]))
    f.write('-1.0\n')
    data.tofile(f)

# Saves a float NumPy image in PHM format
def _save_phm(filename, image):
  with open(filename, 'w') as f:
    num_channels = image.shape[-1]
    if num_channels >= 3:
      f.write('PH\n')
      data = image[..., 0:3]
    elif num_channels == 1:
      f.write('Ph\n')
      data = image[..., 0]
    else:
      f.write('P:\n') # non-standard 2-channel format
      data = image
    data = np.flip(data, 0).astype(np.float16)

    f.write('%d %d\n' % (image.shape[1], image.shape[0]))
    f.write('-1.0\n')
    data.tofile(f)