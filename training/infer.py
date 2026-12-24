#!/usr/bin/env python3

## Copyright 2018 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import os
import time
import torch
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from config import *
from util import *
from dataset import *
from model import *
from color import *
from result import *

# Inference function object
class Infer(object):
  def __init__(self, cfg, device, result=None, is_aux=False):
    # Load the result config
    result_dir = get_result_dir(cfg, result)
    if not os.path.isdir(result_dir):
      error('result does not exist')
    self.result_cfg = load_config(result_dir)
    self.device = device
    self.aovs = get_input_aovs(self.result_cfg.aovs)
    self.main_aov = get_main_aov(self.aovs)
    self.is_aux = is_aux
    self.temporal = self.result_cfg.num_timesteps > 1

    # A prefilter takes only the AOV that it prefilters
    if self.is_aux and self.aovs != {self.main_aov}:
      error(f'prefilter result {result} has auxiliary AOVs')

    # The input images have all input AOVs of the result unless their AOVs are specified, which does not
    # apply to a prefilter. The missing AOVs must be optional AOVs of the result: a result trained
    # without optional AOVs has none to miss.
    image_aovs = self.aovs if self.is_aux or cfg.aovs is None else set(cfg.aovs)
    invalid_aovs = image_aovs - self.aovs
    if invalid_aovs:
      error('AOVs that are not inputs of the result: ' + ' '.join(sorted(invalid_aovs)))
    self.missing_aovs = self.aovs - image_aovs
    optional_aovs = getattr(self.result_cfg, 'optional_aovs', set())
    required_aovs = self.missing_aovs - optional_aovs
    if required_aovs:
      error('result was not trained to do without the AOVs: ' + ' '.join(sorted(required_aovs)))
    partial_groups = get_partial_aov_groups(optional_aovs, self.missing_aovs)
    if partial_groups:
      error('AOVs that can only be missing together: ' + ' '.join(sum(partial_groups, [])))
    self.aovs = image_aovs

    # The inference settings of the command line apply to the main result only: a prefilter runs at the
    # input resolution, with the latest checkpoint and without compilation, in inference as in
    # preprocessing, which has none of these settings
    self.upscale = 1.   if self.is_aux else cfg.upscale
    compile_mode = None if self.is_aux else cfg.compile
    epoch        = None if self.is_aux else cfg.num_epochs

    # Initialize the model
    self.model = get_model(self.result_cfg, inference_only=True)
    self.model.to(device)
    if compile_mode:
      self.model.compile(mode=compile_mode)

    # Load the checkpoint
    checkpoint = load_checkpoint(result_dir, device, epoch, self.model)
    self.epoch = checkpoint['epoch']

    if self.result_cfg.precision == 'mixed' and device.type == 'cpu':
      self.model.float() # CPU does not support FP16, so convert it back to FP32

    # Set the model to evaluation mode
    self.model.eval()

    # Initialize auxiliary feature inference, which a prefilter does not have
    self.aux_infers = {}
    if not self.is_aux:
      for aux_result in set(cfg.aux_results):
        aux_infer = Infer(cfg, device, aux_result, is_aux=True)
        if aux_infer.main_aov not in (self.aovs - {self.main_aov}):
          error(f'result {aux_result} does not correspond to an auxiliary feature')
        self.aux_infers[aux_infer.main_aov] = aux_infer

  # Inference function
  def __call__(self, input, history=None, exposure=None):
    amp_enabled = self.result_cfg.precision == 'mixed' and self.device.type != 'cpu'

    input_size  = input[self.main_aov].shape[-2:]
    output_size = (int(input_size[0] * self.upscale), int(input_size[1] * self.upscale))

    # Get the size that the model pads the image to for the network
    padded_output_size = self.model.get_padded_size(output_size if self.temporal else input_size)

    # The missing AOVs have the values that they had in training
    for aov in self.missing_aovs:
      input[aov] = get_missing_aov_image(aov, input[self.main_aov])

    # Prefilter the auxiliary AOVs
    for aux_aov, aux_infer in self.aux_infers.items():
      input[aux_aov] = aux_infer(input)

    # The exposure is passed as a tensor: compiled code is specialized for the value of a number
    if exposure is not None:
      exposure = torch.as_tensor(exposure, dtype=torch.float32, device=self.device)

    # Filter the main feature
    with torch.autocast('cuda', enabled=amp_enabled):
      if self.main_aov == 'sh1':
        # Iterate over x, y, z
        output_slices = []
        for i in [0, 3, 6]:
          input_slice = input
          input_slice[self.main_aov] = input[self.main_aov][:, i:i+3]
          output_slices.append(self.model(input_slice, padded_output_size=padded_output_size,
                                          exposure=exposure)[self.main_aov])
        output = {self.main_aov: torch.cat(output_slices, dim=1)}
      else:
        if self.temporal:
          # The first frame has no previous frame
          if history is None:
            history = self.model.get_initial_history(input, output_size)
          output, history = self.model(input, history, output_size=output_size,
                                       padded_output_size=padded_output_size, exposure=exposure)
        else:
          output = self.model(input, padded_output_size=padded_output_size, exposure=exposure)

    # Get the final output
    output_main = output[self.main_aov]
    output_main = output_main.float()
    output_main = torch.clamp(output_main, min=0.)

    if self.main_aov != 'col':
      output_main = torch.clamp(output_main, max=1.)

    if self.temporal:
      return output_main, history
    else:
      return output_main

def main():
  # Parse the command line arguments
  cfg = parse_args(description='Performs inference on a dataset using the specified training result.')

  # Initialize the PyTorch device
  device = init_device(cfg)

  # Initialize the inference function
  infer = Infer(cfg, device)
  print('Result:', cfg.result)
  print('Epoch:', infer.epoch)

  # Save the images in background threads to overlap the encoding with inference
  save_threads = 8
  save_pool    = ThreadPoolExecutor(max_workers=save_threads)
  save_futures = deque()

  # Saves an image in the background, waiting for older images to bound the memory usage
  def save_image_async(filename, image, num_channels):
    while len(save_futures) >= save_threads:
      save_futures.popleft().result()
    save_futures.append(save_pool.submit(save_image, filename, image.cpu(), num_channels=num_channels))

  # Iterate over the input datasets
  for data in cfg.data:
    data_dir = get_data_dir(cfg, data)
    image_sample_groups = get_image_sample_groups(data_dir, infer.aovs, target_required=False)

    # Iterate over the images
    print('\nDataset:', data_dir)
    output_dir = os.path.join(cfg.output_dir, data)
    metric_sum = {metric : 0. for metric in cfg.metric}
    metric_count = 0

    # Saves an image to the output directory in different formats, with an optional suffix added to
    # its name
    def save_images(name, image, image_srgb, num_channels, feature_ext=infer.main_aov, suffix=''):
      if feature_ext == 'sh1':
        # Iterate over x, y, z
        for i, axis in [(0, 'x'), (3, 'y'), (6, 'z')]:
          save_images(name, image[:, i:i+3], image_srgb[:, i:i+3], num_channels, 'sh1' + axis, suffix)
        return

      image      = image.squeeze(0)
      image_srgb = image_srgb.squeeze(0)

      # Transform to original range
      if infer.main_aov in {'sh1', 'nrm'}:
        image = image * 2. - 1. # [0..1] -> [-1..1]

      for format in cfg.format:
        filename = os.path.join(output_dir, name % (suffix + '.' + feature_ext)) + '.' + format
        if format in {'exr', 'pfm', 'phm', 'hdr'}:
          save_image_async(filename, image, num_channels[feature_ext])
        else:
          save_image_async(filename, image_srgb, num_channels[feature_ext])

    with torch.inference_mode():
      # Iterate over the image groups
      for group_name, input_seqs, target_seq, _ in image_sample_groups:
        # Create the output directory if it does not exist
        output_group_dir = os.path.join(output_dir, os.path.dirname(group_name))
        if not os.path.isdir(output_group_dir):
          os.makedirs(output_group_dir)

        # Iterate over the input sequences
        for input_seq in input_seqs:
          # Iterate over the images in the sequence
          exposure = None

          for t in range(len(input_seq)):
            input_name = input_seq[t]
            target_name = target_seq[t] if target_seq else None

            tonemap_exposure = 1.

            # Load the target image if it exists
            if target_name:
              target = load_image_record(join_image_name(data_dir, target_name), [infer.main_aov],
                                         device=device)
              target_main = target[infer.main_aov]

              # Determine the tonemap exposure
              if cfg.exposure is not None:
                tonemap_exposure = cfg.exposure
              elif 'exposure' in target:
                tonemap_exposure = target['exposure']

              target_srgb = transform_aov(target_main, infer.main_aov, 'srgb', tonemap_exposure)

            print(input_name % '', '...', end='', flush=True)

            # Load the input image
            input = load_image_record(join_image_name(data_dir, input_name), infer.aovs, device=device)
            input_main = input[infer.main_aov]

            # Determine the tonemap exposure
            if cfg.exposure is not None:
              tonemap_exposure = cfg.exposure
            elif 'exposure' in input:
              tonemap_exposure = input['exposure']

            # Compute the autoexposure value
            if infer.main_aov == 'col':
              prev_exposure = exposure
              exposure = autoexposure(input_main.squeeze(0), fallback=prev_exposure)
              exposure = smooth_autoexposure(exposure, prev_exposure)

            # Infer
            if infer.temporal:
              if t == 0:
                history = None
              output_main, history = infer(input, history, exposure=exposure)
            else:
              output_main = infer(input, exposure=exposure)

            input_srgb  = transform_aov(input_main,  infer.main_aov, 'srgb', tonemap_exposure)
            output_srgb = transform_aov(output_main, infer.main_aov, 'srgb', tonemap_exposure)

            # Compute metrics
            metric_str = ''
            if target_name and cfg.metric:
              for metric in cfg.metric:
                value = compare_images(output_srgb, target_srgb, metric)
                metric_sum[metric] += value
                if metric_str:
                  metric_str += ', '
                metric_str += f'{metric}={value:.4f}'
              metric_count += 1

            # Save the input and output images
            output_suffix = '.' + (cfg.result if cfg.output is None else cfg.output)
            if cfg.num_epochs:
              output_suffix = f'_{infer.epoch}' + output_suffix
            if cfg.save_all:
              save_images(input_name, input_main, input_srgb, input['num_channels'])
            save_images(input_name, output_main, output_srgb, input['num_channels'], suffix=output_suffix)

            # Print metrics
            if metric_str:
              metric_str = ' ' + metric_str
            print(metric_str)

          # Save the target image if it exists
          if cfg.save_all and target_name:
            save_images(target_name, target_main, target_srgb, target['num_channels'])

    # Print summary
    if metric_count > 0:
      metric_str = ''
      for metric in cfg.metric:
        value = metric_sum[metric] / metric_count
        if metric_str:
          metric_str += ', '
        metric_str += f'{metric}_avg={value:.4f}'
      print()
      print(f'{cfg.result}: {metric_str} ({metric_count} images)')

  # Wait for the pending images to be saved
  for future in save_futures:
    future.result()
  save_pool.shutdown()

if __name__ == '__main__':
  main()
