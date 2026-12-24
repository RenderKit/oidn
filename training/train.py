#!/usr/bin/env python3

## Copyright 2018 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import os
import sys
from glob import glob
import time
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter

from config import *
from dataset import *
from model import *
from loss import *
from result import *
from util import *

def main():
  # Parse the command line arguments
  cfg = parse_args(description='Trains a model using preprocessed datasets.')

  # Start the worker(s)
  start_workers(cfg, main_worker)

# Worker function
def main_worker(rank, cfg):
  # Initialize the random seed
  if cfg.seed is not None:
    torch.manual_seed(cfg.seed)

  # Initialize the PyTorch device
  device_id = get_device_id(rank, cfg)
  device = init_device(cfg, device_id)

  # Initialize the worker
  distributed = init_worker(rank, cfg, device)

  # Initialize the model
  model = orig_model = get_model(cfg)
  if cfg.tile_size <= 0 or cfg.tile_size % model.alignment:
    error(f'tile size must be a positive multiple of {model.alignment}')
  model.to(device)
  if cfg.compile:
    model.compile(mode=cfg.compile)
  if distributed:
    model = nn.parallel.DistributedDataParallel(model, device_ids=[device_id])

  # Initialize the loss function
  loss_fn = get_loss_function(cfg)
  loss_fn.to(device)
  if cfg.compile:
    loss_fn.compile(mode=cfg.compile)

  # Initialize the optimizer
  #optimizer = optim.RAdam(model.parameters(), lr=cfg.max_lr)
  optimizer = optim.Adam(model.parameters(), lr=1)

  # Check whether the result already exists
  result_dir = get_result_dir(cfg)
  resume = os.path.isdir(result_dir)

  # Sync the workers (required due to the previous isdir check)
  if distributed:
    dist.barrier()

  # Start or resume training
  if resume:
    if rank == 0:
      print('Resuming result:', cfg.result)

    # Load and verify the config
    result_cfg = load_config(result_dir)
    if set(result_cfg.aovs) != set(cfg.aovs):
      error('input feature set mismatch')
    if getattr(result_cfg, 'optional_aovs', set()) != cfg.optional_aovs:
      error('optional AOV set mismatch')

    # Restore the latest checkpoint
    last_epoch = get_latest_checkpoint_epoch(result_dir)
    checkpoint = load_checkpoint(result_dir, device, last_epoch, orig_model, optimizer)
    step = checkpoint['step']
  else:
    if rank == 0:
      print('Result:', cfg.result)
      os.makedirs(result_dir)

      # Save the config
      save_config(result_dir, cfg)

      # Save the source code
      src_filenames = glob(os.path.join(os.path.dirname(sys.argv[0]), '*.py'))
      src_zip_filename = os.path.join(result_dir, 'src.zip')
      save_zip(src_zip_filename, src_filenames)

    last_epoch = 0
    step = 0

  # Make sure all workers have loaded the checkpoint
  if distributed:
    dist.barrier()

  start_epoch = last_epoch + 1
  if start_epoch > cfg.num_epochs:
    exit() # nothing to do

  # Reset the random seed if resuming result
  if cfg.seed is not None and start_epoch > 1:
    seed = cfg.seed + start_epoch - 1
    torch.manual_seed(seed)

  # Initialize the training dataset
  train_data = TrainingDataset(cfg, cfg.data[0])
  if len(train_data) > 0:
    if rank == 0:
      print('Training images:', len(train_data.strata) * cfg.num_timesteps, 'per epoch of',
            train_data.num_images * cfg.num_timesteps)
  else:
    error('no training images')
  train_loader, train_sampler = get_data_loader(rank, cfg, train_data, shuffle=True,
                                                strata=train_data.strata)
  train_steps_per_epoch = len(train_loader)
  if train_steps_per_epoch == 0:
    error('not enough training images for the batch size')

  # Initialize the validation dataset
  valid_data = ValidationDataset(cfg, cfg.data[1]) if len(cfg.data) > 1 else None
  if valid_data is not None and len(valid_data) > 0:
    if rank == 0:
      print('Validation images:', valid_data.num_images * cfg.num_timesteps)
    valid_loader, valid_sampler = get_data_loader(rank, cfg, valid_data, shuffle=False)
    valid_steps_per_epoch = len(valid_loader)
    if valid_steps_per_epoch == 0:
      error('not enough validation images for the batch size')
  else:
    valid_steps_per_epoch = 0

  # Initialize the learning rate scheduler
  # lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
  #   optimizer,
  #   cfg.num_epochs,
  #   last_epoch=last_epoch-1)
  lr_scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=cfg.max_lr,
    total_steps=cfg.num_epochs,
    pct_start=cfg.lr_warmup,
    anneal_strategy='cos',
    div_factor=(25. if cfg.lr is None else cfg.max_lr / cfg.lr),
    final_div_factor=1e4,
    last_epoch=last_epoch-1)

  if lr_scheduler.last_epoch != last_epoch:
    error('failed to restore LR scheduler state')

  # We decay the normalization during training, starting with full norm and ending with no norm
  def get_norm_weight(epoch):
    if cfg.num_epochs <= 1:
      return 0.

    decay_begin = cfg.lr_warmup
    decay_end   = 0.9
    if not (0. <= decay_begin < decay_end <= 1.):
      error('invalid normalization decay schedule')

    decay = (epoch - 1) / (cfg.num_epochs - 1)
    if decay <= decay_begin:
      return 1.
    elif decay >= decay_end:
      return 0.
    else:
      t = (decay - decay_begin) / (decay_end - decay_begin)
      return 0.5 * (1. - np.cos(np.pi * np.pow(1. - t, 2.)))

  # Only a model with the decayed layer norm has a norm weight to report; a batch norm model keeps
  # its normalization enabled throughout and folds it away at export
  has_norm_decay = orig_model.has_norm_decay()

  # Check whether AMP is enabled
  amp_enabled = cfg.precision == 'mixed'

  if amp_enabled:
    # Initialize the gradient scaler
    scaler = torch.amp.GradScaler()

  # Initialize the summary writer
  log_dir = get_result_log_dir(result_dir)
  if rank == 0:
    summary_writer = SummaryWriter(log_dir)
    if step == 0:
      summary_writer.add_scalar('learning_rate', lr_scheduler.get_last_lr()[0], 0)
      if has_norm_decay:
        summary_writer.add_scalar('norm_weight', get_norm_weight(1), 0)

  # Training and evaluation loops
  if rank == 0:
    print()
    progress_format = '%-5s %' + str(len(str(cfg.num_epochs))) + 'd/%d:' % cfg.num_epochs
    total_start_time = time.time()

  # Moves a batch of data to the device, converting all float data to float32
  def batch_to_device(batch):
    for key in batch:
      if isinstance(batch[key], torch.Tensor):
        dtype = torch.float32 if batch[key].dtype in {torch.float16, torch.bfloat16} else None
        batch[key] = batch[key].to(device, dtype, non_blocking=True)
      elif isinstance(batch[key], dict):
        batch_to_device(batch[key])
      else:
        error('unexpected data type in batch')

  def forward_pass(batch):
    with torch.autocast('cuda', enabled=amp_enabled):
      if cfg.num_timesteps == 1:
        # Extract timestep
        input  = {key: batch['input'][key].squeeze(1)  for key in batch['input']}
        target = {key: batch['target'][key].squeeze(1) for key in batch['target']}

        output = model(input, exposure=input.get('exposure'))
        loss, loss_parts = loss_fn(output, target)
      else:
        # Iterate over the time steps
        loss = 0
        loss_parts = {} # for logging only

        prev_target = None
        prev_output = None
        history_age = None

        input_size = batch.get('input_size')

        for t in range(cfg.num_timesteps):
          # Extract timestep
          input  = {key: batch['input'][key][:, t]  for key in batch['input']}
          target = {key: batch['target'][key][:, t] for key in batch['target']}

          # The first timestep has no previous frame
          if t == 0:
            history = orig_model.get_initial_history(input)

          output, history = model(input, history, input_size, exposure=input.get('exposure'))
          step_loss, step_loss_parts, history_age = \
            loss_fn(output, target, prev_output, prev_target, history_age)
          loss += step_loss
          for key, value in step_loss_parts.items():
            loss_parts[key] = loss_parts.get(key, 0.) + value

          prev_target = target
          prev_output = output

        loss /= cfg.num_timesteps
        loss_parts = {key: value / cfg.num_timesteps for key, value in loss_parts.items()}

    return loss, loss_parts

  for epoch in range(start_epoch, cfg.num_epochs+1):
    norm_weight = get_norm_weight(epoch)
    orig_model.set_norm_weight(norm_weight)

    # Switch to training mode
    model.train()
    train_loss = 0.
    train_loss_parts = {}

    # Iterate over the batches
    train_sampler.set_epoch(epoch)

    if rank == 0:
      num_perf_steps = 0
      start_time = perf_start_time = time.time()
      progress = ProgressBar(train_steps_per_epoch, progress_format % ('Train', epoch))

    for i, batch in enumerate(train_loader, 0):
      if cfg.device == 'cuda' and cfg.compile in {'reduce-overhead', 'max-autotune'}:
        torch.compiler.cudagraph_mark_step_begin()

      batch_to_device(batch)

      # Run a training step
      optimizer.zero_grad()

      loss, loss_parts = forward_pass(batch)

      if amp_enabled:
        scaler.scale(loss).backward()

        #scaler.unscale_(optimizer)
        #torch.nn.utils.clip_grad_norm_(model.parameters(), 0.001)

        scaler.step(optimizer)
        scaler.update()
      else:
        loss.backward()
        optimizer.step()

      # Next step
      step += 1
      train_loss += loss.detach()
      for key, value in loss_parts.items():
        train_loss_parts[key] = train_loss_parts.get(key, 0.) + value

      if rank == 0:
        num_perf_steps += 1
        duration = time.time() - perf_start_time
        images_per_sec = num_perf_steps * cfg.num_timesteps * cfg.batch_size / duration
        if progress.next('(%.1f images/s)' % images_per_sec):
          num_perf_steps = 0
          perf_start_time = time.time()

    # Get and update the learning rate
    lr = lr_scheduler.get_last_lr()[0]
    lr_scheduler.step()

    # Compute the average training loss
    if distributed:
      dist.all_reduce(train_loss, op=dist.ReduceOp.SUM)
      for key in train_loss_parts:
        dist.all_reduce(train_loss_parts[key], op=dist.ReduceOp.SUM)

    train_loss = train_loss.item() / (train_steps_per_epoch * cfg.num_devices)
    train_loss_parts = {key: value.item() / (train_steps_per_epoch * cfg.num_devices)
                        for key, value in train_loss_parts.items()}

    # Write summary
    if rank == 0:
      summary_writer.add_scalar('learning_rate', lr, epoch)
      if has_norm_decay:
        summary_writer.add_scalar('norm_weight', norm_weight, epoch)
      summary_writer.add_scalar('loss', train_loss, epoch)
      for key, value in train_loss_parts.items():
        summary_writer.add_scalar(key + '_loss', value, epoch)

      # Gradients
      # for name, param in orig_model.named_parameters():
      #   if param.grad is not None:
      #     summary_writer.add_histogram(f'grad/{name}', param.grad, epoch)

    # Print stats
    if rank == 0:
      duration = time.time() - start_time
      total_duration = time.time() - total_start_time
      images_per_sec = train_steps_per_epoch * cfg.num_timesteps * cfg.batch_size / duration
      eta = ((cfg.num_epochs - epoch) * total_duration / (epoch + 1 - start_epoch))
      progress.finish('loss=%.6f, lr=%.6f (%.1f images/s, %s, eta %s)'
                      % (train_loss, lr, images_per_sec, format_time(duration), format_time(eta, precision=2)))

    #if train_loss < 0.0105:
    #  break

    if ((cfg.num_valid_epochs > 0 and epoch % cfg.num_valid_epochs == 0) or epoch == cfg.num_epochs) \
      and valid_steps_per_epoch > 0:
      # Validation
      if rank == 0:
        num_perf_steps = 0
        start_time = perf_start_time = time.time()
        progress = ProgressBar(valid_steps_per_epoch, progress_format % ('Valid', epoch))

      # Switch to evaluation mode
      model.eval()
      valid_loss = 0.

      # Iterate over the batches
      with torch.no_grad():
        for _, batch in enumerate(valid_loader, 0):
          if cfg.device == 'cuda' and cfg.compile in {'reduce-overhead', 'max-autotune'}:
            torch.compiler.cudagraph_mark_step_begin()

          batch_to_device(batch)
          loss, _ = forward_pass(batch)

          # Next step
          valid_loss += loss.detach()
          if rank == 0:
            num_perf_steps += 1
            duration = time.time() - perf_start_time
            images_per_sec = num_perf_steps * cfg.num_timesteps * cfg.batch_size / duration
            if progress.next('(%.1f images/s)' % images_per_sec):
              num_perf_steps = 0
              perf_start_time = time.time()

      # Compute the average validation loss
      if distributed:
        dist.all_reduce(valid_loss, op=dist.ReduceOp.SUM)
      valid_loss = valid_loss.item() / (valid_steps_per_epoch * cfg.num_devices)

      # Write summary
      if rank == 0:
        summary_writer.add_scalar('valid_loss', valid_loss, epoch)

      # Print stats
      if rank == 0:
        duration = time.time() - start_time
        images_per_sec = valid_steps_per_epoch * cfg.num_timesteps * cfg.batch_size / duration
        progress.finish('loss=%.6f (%.1f images/s, %.1fs)'
                        % (valid_loss, images_per_sec, duration))

    if (rank == 0) and ((cfg.num_save_epochs > 0 and epoch % cfg.num_save_epochs == 0) or epoch == cfg.num_epochs):
      # Save a checkpoint
      save_checkpoint(result_dir, epoch, step, orig_model, optimizer)

  # Print final stats
  if rank == 0:
    total_duration = time.time() - total_start_time
    print('\nFinished (%s)' % format_time(total_duration))

  # Cleanup
  cleanup_worker(cfg)

if __name__ == '__main__':
  main()
