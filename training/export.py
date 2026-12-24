#!/usr/bin/env python3

## Copyright 2018 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import os
from glob import glob
import numpy as np
import torch
import torch.nn as nn

from config import *
from util import *
from model import *
from result import *
import tza

def write_tensor(output_file, name, tensor, layout, dtype=None):
  print(name, list(tensor.shape), dtype if dtype is not None else tensor.dtype)
  output_file.write(name, tensor.contiguous(), layout, dtype=dtype)

# Returns the per-output-channel scale and offset that replace a normalization, or (None, None) if
# there is nothing left to fold
def get_norm_fold(name, norm):
  if norm is None:
    return None, None

  if isinstance(norm, nn.BatchNorm2d):
    # In inference mode batch norm is affine per output channel:
    #   y = weight * (x - running_mean) / sqrt(running_var + eps) + bias = x * scale + offset
    if norm.running_mean is None or norm.running_var is None:
      error('cannot export %s: batch norm was built without running statistics' % name)
    scale = torch.rsqrt(norm.running_var.float() + norm.eps)
    if norm.weight is not None:
      scale = scale * norm.weight.float()
    offset = -norm.running_mean.float() * scale
    if norm.bias is not None:
      offset = offset + norm.bias.float()
    return scale, offset

  if not isinstance(norm, DecayedLayerNorm):
    error('cannot export %s: unsupported normalization' % name)

  # Layer norm normalizes over the input, so it has no fixed affine form and cannot be folded.
  # It must have been decayed to zero during training.
  if norm.norm_weight.item() != 0.:
    error('cannot export %s with enabled normalization' % name)
  return None, None

# Exports a convolution with its normalization folded, given the quantizers of its input and output, and
# that of the residual added to its output if it has one
def export_conv(output_file, name, conv, norm=None, in_quantizer=None, out_quantizer=None,
                residual=False, res_quantizer=None):
  norm_scale, norm_offset = get_norm_fold(name, norm)
  output_scale = out_quantizer.get_step_size() if out_quantizer is not None else None

  if isinstance(conv, QConv2d):
    if in_quantizer is None:
      error('missing input activation scale for quantized convolution %s' % name)

    input_scale = in_quantizer.get_step_size()
    weight = conv.weight_quantizer.quantize(conv.weight)
    # 4-bit weights are stored packed two values per byte; 8-bit weights use one int8 per value
    weight_dtype = tza.int4 if conv.weight_quantizer.bits == 4 else None
    weight_scale = conv.weight_quantizer.get_step_size()
    scale = input_scale * weight_scale
    bias = conv.bias.float()

    # Fold batch norm into the scale and bias instead of into the weights. The weights are already
    # snapped to the integer grid the runtime multiplies by, so rescaling them per channel would
    # change the values the model was trained with; the runtime computes acc * scale + bias and
    # batch norm is affine per output channel, so absorbing it here is exact.
    if norm_scale is not None:
      scale = scale * norm_scale
      bias  = bias * norm_scale + norm_offset

    # Fold the output activation quantizer's step size into the scale and bias, so the runtime gets
    # the result directly in quantized units and does not have to rescale. Must stay OUT OF PLACE:
    # Tensor.float() returns the tensor itself when it is already float32, so an in-place /= here
    # would divide the model's live nn.Parameter and corrupt it for any subsequent use.
    if output_scale is not None:
      scale = scale / output_scale
      bias  = bias / output_scale

    write_tensor(output_file, name + '.weight', weight, 'oihw', dtype=weight_dtype)
    write_tensor(output_file, name + '.scale', scale, 'x')
    write_tensor(output_file, name + '.bias', bias, 'x')

    # The runtime adds the residual in the same quantized units: its values times the ratio of its
    # step size to the output one
    if residual:
      if res_quantizer is None or output_scale is None:
        error('missing residual or output activation scale for quantized convolution %s' % name)
      residual_scale = res_quantizer.get_step_size() / output_scale
      write_tensor(output_file, name + '.residual_scale', residual_scale.reshape(1), 'x')
  else:
    if residual:
      error('residual on a convolution without quantization %s' % name)
    weight = conv.weight.float()
    bias   = conv.bias.float()

    # No quantization scale here to absorb it, so fold batch norm into the weights and bias
    if norm_scale is not None:
      weight = weight * norm_scale.reshape(-1, 1, 1, 1)
      bias   = bias * norm_scale + norm_offset

    # Out of place -- see the note above; conv.weight/conv.bias are already float32 here. The
    # reshape aligns a per-channel step size with the output channel axis, as in the norm fold
    if output_scale is not None:
      weight = weight / output_scale.reshape(-1, 1, 1, 1)
      bias   = bias / output_scale

    write_tensor(output_file, name + '.weight', weight.half(), 'oihw')
    write_tensor(output_file, name + '.bias', bias, 'x')

# Exports the convolutions of the embedding block, which are not quantized: only its output is
def export_embed_conv_block(output_file, name, block):
  export_conv(output_file, name + '.conv_a', block.conv_a, norm=block.norm_a)
  export_conv(output_file, name + '.conv_b', block.conv_b, norm=block.norm_b,
              out_quantizer=block.out_quantizer)

# Exports the convolutions of a block: each reads the quantized output of the previous one, the
# projection adds the output of the spatial convolution, and the feature head reads the last layer
# before it
def export_conv_block(output_file, name, block):
  export_conv(output_file, name + '.spat_conv', block.spat_conv, norm=block.spat_norm,
              in_quantizer=block.in_quantizer, out_quantizer=block.spat_quant)
  if block.expd_conv is not None:
    export_conv(output_file, name + '.expd_conv', block.expd_conv,
                in_quantizer=block.spat_quant, out_quantizer=block.expd_quant)
  if block.proj_conv is not None:
    export_conv(output_file, name + '.proj_conv', block.proj_conv,
                in_quantizer=block.expd_quant, out_quantizer=block.proj_quant,
                residual=True, res_quantizer=block.spat_quant)
  if block.fe_conv is not None:
    export_conv(output_file, name + '.fe_conv', block.fe_conv,
                in_quantizer=block.out_quantizer, out_quantizer=block.fe_quant)

# Exports the model-level constants the runtime needs alongside the weights. The accumulation scale is
# derived from the training configuration rather than learned, so it is kept as a plain Python scalar
# on the model (see FloatQuant.step_size for why) and only becomes a tensor here. The depth separation
# threshold of the input disocclusion mask is a constant. Scalars are stored as one-element tensors, like
# the per-tensor activation scales.
def export_constants(output_file, model):
  if model.temporal:
    write_tensor(output_file, 'accum_scale', torch.tensor([model.accum_scale]), 'x')
    write_tensor(output_file, 'disocclusion_threshold', torch.tensor([DISOCCLUSION_THRESHOLD]), 'x')

# Exports the scales of the inputs of an UpsampleAdd in the units of its output, which are 1: they share
# its quantizer, and the runtime adds them with saturation
def export_upsample_add(output_file, name, block):
  if block.out_quantizer is None or block.up_quantizer is None or block.skip_quantizer is None:
    error('missing activation scale for the additive skip %s' % name)
  output_scale = block.out_quantizer.get_step_size()
  write_tensor(output_file, name + '.up_scale',
               (block.up_quantizer.get_step_size() / output_scale).reshape(1), 'x')
  write_tensor(output_file, name + '.skip_scale',
               (block.skip_quantizer.get_step_size() / output_scale).reshape(1), 'x')

def export_weights(output_file, model):
  for name, module in model.feature_extract.named_children():
    if isinstance(module, EmbedConvBlock):
      export_embed_conv_block(output_file, name, module)
    elif isinstance(module, ConvBlock):
      export_conv_block(output_file, name, module)
    elif isinstance(module, UpsampleAdd):
      export_upsample_add(output_file, name, module)

def main():
  # Parse the command line arguments
  cfg = parse_args(description='Exports a trained model to the runtime weights (TZA) or some other format.')

  print('Result:', cfg.result)

  if cfg.target == 'package':
    # Get the output filename
    if cfg.output:
      output_filename = cfg.output
    else:
      output_filename = os.path.join(cfg.results_dir, cfg.result) + '.zip'
    print('Output:', output_filename)

    # Get the list of files that belong to the result (latest checkpoint only)
    result_dir = get_result_dir(cfg)
    filenames = [get_config_filename(result_dir)]
    filenames.append(get_checkpoint_state_filename(result_dir))
    latest_epoch = get_latest_checkpoint_epoch(result_dir)
    filenames.append(get_checkpoint_filename(result_dir, latest_epoch))
    filenames += glob(os.path.join(get_result_log_dir(result_dir), 'events.out.*'))
    filenames += glob(os.path.join(result_dir, 'src.*'))

    # Save the ZIP file
    save_zip(output_filename, filenames, root_dir=cfg.results_dir)
  else:
    # Initialize the PyTorch device
    device = init_device(cfg)

    # Load the result config
    result_dir = get_result_dir(cfg)
    if not os.path.isdir(result_dir):
      error('result does not exist')
    result_cfg = load_config(result_dir)

    # Initialize the model
    if cfg.target in {'weights', 'onnx', 'onnx_noparams'}:
      model = get_model(result_cfg, inference_only=True)
      model.to(device)
    else:
      model = None

    # Load the checkpoint
    checkpoint = load_checkpoint(result_dir, device, cfg.num_epochs, model)
    epoch = checkpoint['epoch']
    print('Epoch:', epoch)

    if cfg.target == 'weights':
      # Save the weights to a TZA file
      if cfg.output:
        output_filename = cfg.output
      else:
        output_filename = os.path.join(result_dir, cfg.result)
        if cfg.num_epochs:
          output_filename += '_%d' % epoch
        output_filename += '.tza'
      print('Output:', output_filename)
      print()

      with tza.Writer(output_filename) as output_file:
        model.eval()
        with torch.no_grad():
          export_constants(output_file, model)
          export_weights(output_file, model)
    elif cfg.target in {'onnx', 'onnx_noparams'}:
      # Export the model to ONNX
      if cfg.output:
        output_filename = cfg.output
      else:
        output_filename = os.path.join(result_dir, cfg.result)
        if cfg.target != 'onnx_noparams' and cfg.num_epochs:
          output_filename += '_%d' % epoch
        output_filename += '.onnx'
      print('Output:', output_filename)
      print()

      W, H = 1920, 1080
      C = len(get_model_aov_channels(get_input_aovs(result_cfg.aovs)))
      dtype = torch.float32 if device.type == 'cpu' else torch.float16
      input_shape = [1, C, round_up(H, model.alignment), round_up(W, model.alignment)]
      input = torch.zeros(input_shape, dtype=dtype, device=device)
      model.to(dtype=dtype)

      torch.onnx.export(model, input, output_filename,
                        opset_version=11,
                        export_params=(cfg.target != 'onnx_noparams'),
                        input_names=['input'],
                        output_names=['output'])

if __name__ == '__main__':
  main()
