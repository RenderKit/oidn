#!/usr/bin/env python3

## Copyright 2018 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import os
import shutil
import queue
import multiprocessing as mp
import torch
import time

from config import *
from util import *
from dataset import *
from model import *
from color import *
from infer import Infer
import tza

# Returns a preprocessed image with the specified AOVs (also changes the original image!)
def preprocess_image(cfg, image, aovs, exposure, aux_infers=None):
  main_aov = get_main_aov(cfg.aovs)
  num_main_channels = len(get_aov_channels(main_aov))
  all_channels = get_aov_channels(aovs)

  if main_aov == 'col':
    # Apply the HDR exposure
    image[0:num_main_channels] *= exposure

  # Prefilter the auxiliary AOVs
  if aux_infers:
    with torch.no_grad():
      for aux_aov, aux_infer in aux_infers.items():
        aux_channels = get_aov_channels(aux_aov)
        aux_channel_indices = get_channel_indices(aux_channels, all_channels)
        aux = image[aux_channel_indices].unsqueeze(0)
        aux = aux_infer({aux_aov: aux})
        image[aux_channel_indices] = aux.squeeze(0)

  # Convert to FP16, except the depth, and pack the bytes
  return pack_image(image, aovs)

def preprocess_image_metadata(metadata):
  # Remove entries that are already applied to the images
  for key in ('exposure', 'motion_scale'):
    metadata.pop(key, None)
  return metadata

# Stacks the metadata of multiple images along the time dimension
def stack_image_metadata(metadata_list):
  if not metadata_list:
    return None

  stacked_metadata = {}
  for key in metadata_list[0].keys():
    values = [metadata.get(key) for metadata in metadata_list]
    if any(values):
      stacked_metadata[key] = values

  return stacked_metadata

# Preprocesses a group of input and target images at different SPPs
def preprocess_sample_group(device, cfg, input_dir, output_tza, input_seqs, target_seq, input_strata,
                            aux_infers):
  samples = []
  metadata = {}

  # Load the target images
  target_metadata = [load_image_metadata(join_image_name(input_dir, img))
                     for img in target_seq]

  target_images = [load_image_aovs(join_image_name(input_dir, img), cfg.target_aovs,
                                   metadata=target_metadata[i], device=device)[0]
                   for i, img in enumerate(target_seq)]

  # Compute the autoexposure value for the middle target image
  exposure = autoexposure(target_images[len(target_images) // 2]) if cfg.main_aov == 'col' else 1.

  # Preprocess the target images
  target_metadata = [preprocess_image_metadata(metadata) for metadata in target_metadata]
  target_images = [preprocess_image(cfg, img, cfg.target_aovs, exposure) for img in target_images]

  # Split the target images into potentially overlapping tiles
  H, W = target_images[0].shape[-2:]
  TH = (H + cfg.tile_size - 1) // cfg.tile_size
  TW = (W + cfg.tile_size - 1) // cfg.tile_size

  # Compute where the tiles begin in the target images
  tile_h0 = [(th * (H - cfg.tile_size)) // max(TH - 1, 1) for th in range(TH)]
  tile_w0 = [(tw * (W - cfg.tile_size)) // max(TW - 1, 1) for tw in range(TW)]

  for th in range(TH):
    for tw in range(TW):
      # Compute the tile coordinates
      h0 = tile_h0[th]
      w0 = tile_w0[tw]
      h1 = h0 + cfg.tile_size
      w1 = w0 + cfg.tile_size

      # Save the tile
      target_tile_name = (target_seq[0] + '#tile_%d_%d') % ('', th, tw)
      target_tile = [img[:, h0:h1, w0:w1] for img in target_images]
      target_tile = torch.stack(target_tile, dim=0) # stack along the time dimension
      output_tza.write(target_tile_name, target_tile, 'dchw', compressed=True)

  # Add the metadata
  target_metadata = stack_image_metadata(target_metadata) # stack along the time dimension
  if any(target_metadata):
    metadata[target_seq[0] % ''] = target_metadata

  # Process the input images
  assert len(input_strata) == len(input_seqs)
  for input_seq, input_stratum in zip(input_seqs, input_strata):
    # Load the images
    input_metadata = [load_image_metadata(join_image_name(input_dir, img))
                      for img in input_seq]

    input_images = [load_image_aovs(join_image_name(input_dir, img), cfg.input_aovs,
                                    metadata=input_metadata[i], device=device)[0]
                    for i, img in enumerate(input_seq)]

    # Compute the exposures of the frames as inference does, relative to that which the images are
    # preprocessed with
    input_metadata = [preprocess_image_metadata(metadata) for metadata in input_metadata]
    if cfg.main_aov == 'col':
      image_exposure = None
      for image, image_metadata in zip(input_images, input_metadata):
        image_exposure = smooth_autoexposure(autoexposure(image, fallback=image_exposure), image_exposure)
        image_metadata['exposure'] = image_exposure / exposure

    # Preprocess the images
    input_images = [preprocess_image(cfg, img, cfg.input_aovs, exposure, aux_infers)
                    for img in input_images]

    # Split the image into potentially overlapping tiles
    # The input image tile size is scaled according to the input and target image sizes
    IH, IW = input_images[0].shape[-2:]
    if cfg.tile_size * IW % W != 0 or cfg.tile_size * IH % H != 0 or \
      cfg.tile_size * IW // W != cfg.tile_size * IH // H:
      error('the input and target image sizes are not compatible for tiling')
    input_tile_size = cfg.tile_size * IW // W

    # The input tiles begin where the target tiles do, which must be at whole pixels of the input images
    if any(h0 * IH % H != 0 for h0 in tile_h0) or any(w0 * IW % W != 0 for w0 in tile_w0):
      error('the input and target tiles cannot be aligned, use a different tile size')

    for th in range(TH):
      for tw in range(TW):
        # Compute the tile coordinates
        h0 = tile_h0[th] * IH // H
        w0 = tile_w0[tw] * IW // W
        h1 = h0 + input_tile_size
        w1 = w0 + input_tile_size

        # Save the tile
        input_tile_name = (input_seq[0] + '#tile_%d_%d') % ('', th, tw)
        input_tile = [img[:, h0:h1, w0:w1] for img in input_images]
        input_tile = torch.stack(input_tile, dim=0) # stack along the time dimension
        output_tza.write(input_tile_name, input_tile, 'dchw', compressed=True)

        # Add the sample: those of the target with the same stratum are variants of each other
        target_tile_name = (target_seq[0] + '#tile_%d_%d') % ('', th, tw)
        samples.append({'input': input_tile_name, 'target': target_tile_name, 'stratum': input_stratum})

    # Add the metadata
    input_metadata = stack_image_metadata(input_metadata) # stack along the time dimension
    if any(input_metadata):
      metadata[input_seq[0] % ''] = input_metadata

  return samples, metadata

# Preprocessing worker function
def worker(device_id, cfg, input_dir, output_tza, input_queue, output_queue):
  # Initialize the PyTorch device
  device = init_device(cfg, device_id)

  # Initialize auxiliary AOV inference
  aux_infers = {}
  for aux_result in set(cfg.aux_results):
    aux_infer = Infer(cfg, device, aux_result, is_aux=True)
    if aux_infer.main_aov not in (cfg.aovs - {cfg.main_aov}):
      error(f'result {aux_result} does not correspond to an auxiliary AOV')
    aux_infers[aux_infer.main_aov] = aux_infer

  # Process the input queue
  while True:
    try:
      args = input_queue.get_nowait()
    except queue.Empty:
      break
    input_seqs, target_seq, input_strata = args
    output = preprocess_sample_group(device, cfg, input_dir, output_tza, input_seqs, target_seq, input_strata,
                                     aux_infers)
    output_queue.put(output)

# Returns the AOVs of the input images and of the target images, which also have the AOVs that the
# loss uses
def get_input_target_aovs(cfg):
  main_aov = get_main_aov(cfg.aovs)
  if cfg.clean_aux:
    return {main_aov}, cfg.aovs
  else:
    return get_input_aovs(cfg.aovs), {main_aov} | get_loss_aovs(cfg.aovs, cfg.num_timesteps > 1)

def main():
  # Parse the command line arguments
  cfg = parse_args(description='Preprocesses training and validation datasets.')

  # Set the version of the preprocessing, which is saved with the datasets
  cfg.preproc_version = PREPROC_VERSION

  # Get the input and target AOVs
  cfg.main_aov = get_main_aov(cfg.aovs)
  cfg.input_aovs, cfg.target_aovs = get_input_target_aovs(cfg)

  # Preprocesses a dataset
  def preprocess_dataset(input_name, output_name=None):
    input_dir = get_data_dir(cfg, input_name)
    print('\nDataset:', input_dir)
    if not os.path.isdir(input_dir):
      print('Not found')
      return

    # Create the output directory
    if not output_name:
      output_name = input_name
    output_name += '.' + WORKER_UID
    output_dir = os.path.join(cfg.preproc_dir, output_name)
    os.makedirs(output_dir)

    # Get image sample groups, also those without usable target images
    sample_seq_groups = get_image_sample_groups(input_dir, cfg.input_aovs, cfg.target_aovs,
                                                target_required=False, input_variant=cfg.input_variant,
                                                progress=True)

    # Skip the sequences whose target images are missing or lack some of their AOVs
    num_seqs = len(sample_seq_groups)
    sample_seq_groups = [(group_name, input_seqs, target_seq, input_strata)
                         for group_name, input_seqs, target_seq, input_strata in sample_seq_groups
                         if target_seq]
    if len(sample_seq_groups) < num_seqs:
      print(f'Skipped {num_seqs - len(sample_seq_groups)} of {num_seqs} sequences without the AOVs of the '
            f'target images ({", ".join(sorted(cfg.target_aovs))})')

    # Skip the sequences that are shorter than the number of timesteps
    num_seqs = len(sample_seq_groups)
    sample_seq_groups = [(group_name, input_seqs, target_seq, input_strata)
                         for group_name, input_seqs, target_seq, input_strata in sample_seq_groups
                         if len(target_seq) >= cfg.num_timesteps]
    if len(sample_seq_groups) < num_seqs:
      print(f'Skipped {num_seqs - len(sample_seq_groups)} of {num_seqs} sequences shorter than '
            f'{cfg.num_timesteps} frames')

    if not sample_seq_groups:
      print('Empty')
      return

    # Split the sequences into potentially overlapping subsequences, or keep only their first frame
    sample_subseq_groups = []
    for group_name, input_seqs, target_seq, input_strata in sample_seq_groups:
      if cfg.first_frame_only:
        num_subseqs = 1
      else:
        num_subseqs = (len(target_seq) + cfg.num_timesteps - 1) // cfg.num_timesteps
      for i in range(num_subseqs):
        t0 = (i * (len(target_seq) - cfg.num_timesteps)) // max(num_subseqs - 1, 1)
        t1 = t0 + cfg.num_timesteps

        input_subseqs = [input_seq[t0:t1] for input_seq in input_seqs]
        target_subseq = target_seq[t0:t1]

        sample_subseq_groups.append((group_name, input_subseqs, target_subseq, input_strata))

    start_time = time.time()

    # Preprocess the subsequences in parallel using multiple processes
    num_worker_processes = cfg.num_workers * cfg.num_devices

    manager = mp.Manager()
    input_queue  = manager.Queue()
    output_queue = manager.Queue()

    num_sample_subseq_groups = len(sample_subseq_groups)
    for _, input_seqs, target_seq, input_strata in sample_subseq_groups:
      input_queue.put((input_seqs, target_seq, input_strata))

    tza_filename = os.path.join(output_dir, 'images.tza')
    with tza.MultiprocessWriter(tza_filename, manager=manager) as output_tza:
      output_tza_proxy = output_tza.get_proxy()

      worker_processes = []
      for rank in range(num_worker_processes):
        device_id = (cfg.device_id + rank) % cfg.num_devices
        worker_process = mp.Process(
          target=worker,
          args=(device_id, cfg, input_dir, output_tza_proxy, input_queue, output_queue)
        )
        worker_process.start()
        worker_processes.append(worker_process)

      samples = []
      metadata = {}
      progress = ProgressBar(num_sample_subseq_groups, 'Preprocessing')
      for _ in range(num_sample_subseq_groups):
        # Wait for the next result, unless a worker has failed
        while True:
          try:
            group_samples, group_metadata = output_queue.get(timeout=1.)
            break
          except queue.Empty:
            if any(worker_process.exitcode for worker_process in worker_processes):
              for worker_process in worker_processes:
                worker_process.terminate()
              error('a worker process has failed')
        samples  += group_samples
        metadata |= group_metadata
        progress.next()
      progress.finish()

      for worker_process in worker_processes:
        worker_process.join()

    # Save the samples in the dataset
    samples_filename = os.path.join(output_dir, 'samples.json')
    save_json(samples_filename, samples)

    # Save the metadata
    if metadata:
      metadata_filename = os.path.join(output_dir, 'metadata.json')
      save_json(metadata_filename, metadata)

    # Save the config
    save_config(output_dir, cfg)

    # Print the duration
    duration = time.time() - start_time
    print('Completed in ', format_time(duration))

  mp.set_start_method('spawn')

  # Preprocess the datasets
  for i in range(len(cfg.data)):
    input_name  = cfg.data[i]
    output_name = cfg.output[i] if cfg.output and i < len(cfg.output) else None
    preprocess_dataset(input_name, output_name)

if __name__ == '__main__':
  main()