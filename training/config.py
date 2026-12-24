## Copyright 2018 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import os
import sys
import argparse
import time
from packaging import version
import torch

from util import *

# Returns the main AOV from a set of AOVs
def get_main_aov(aovs):
  if len(aovs) > 1:
    aovs = aovs & {'col', 'sh1'}
    if len(aovs) > 1:
      error('multiple main AOVs specified')
  if not aovs:
    error('no main AOV specified')
  return list(aovs)[0]

def get_albedo_aovs(aovs):
  return aovs & {'alb', 'dalb', 'salb'}

# Returns the diffuse and specular albedo AOVs, which images have both or neither of
def get_split_albedo_aovs(aovs):
  return aovs & {'dalb', 'salb'}

def get_normal_aovs(aovs):
  return aovs & {'nrm'}

def get_depth_aovs(aovs):
  return aovs & {'z'}

def get_misc_aovs(aovs):
  return aovs & {'rgh'}

def get_motion_aovs(aovs, bidir=True):
  if bidir:
    return aovs & {'mvb', 'mvzb', 'mvf'}
  else:
    return aovs & {'mvb', 'mvzb'}

# Returns the disocclusion mask AOVs, which pair with the backward (docb) and the forward (docf) motion
# vectors. Only the target images have them: the model does not get them, so inference does not need
# them.
def get_disocclusion_aovs(aovs):
  return aovs & {'docb', 'docf'}

# Returns the AOVs of the input images: all but those that only the target images have
def get_input_aovs(aovs):
  return aovs - get_disocclusion_aovs(aovs)

# Returns the AOVs of the target images that the loss uses besides the main AOV: the disocclusion masks,
# and without the backward one, the depth and the backward motion vectors that the temporal loss computes
# its masks from
def get_loss_aovs(aovs, temporal):
  loss_aovs = get_disocclusion_aovs(aovs)
  if temporal and 'docb' not in aovs:
    loss_aovs |= get_depth_aovs(aovs) | (aovs & {'mvzb'})
  #loss_aovs |= aovs & {'mvzb'} # backward motion vectors with the depth change
  return loss_aovs

# Returns the auxiliary AOVs that a model can be trained to do without, which inference may then leave
# out: all but the depth of a temporal model, which reprojects its history with it
def get_optional_aovs(aovs, temporal):
  optional_aovs = get_albedo_aovs(aovs) | get_normal_aovs(aovs) | get_misc_aovs(aovs)
  if not temporal:
    optional_aovs |= get_depth_aovs(aovs)
  return optional_aovs - {get_main_aov(aovs)}

# Returns the specified optional AOVs in the groups that are missing only together, each sorted: the
# diffuse and specular albedos, and every other AOV by itself
def get_optional_aov_groups(optional_aovs):
  split_albedo_aovs = get_split_albedo_aovs(optional_aovs)
  groups = [sorted(split_albedo_aovs)] if split_albedo_aovs else []
  return groups + [[aov] for aov in sorted(optional_aovs - split_albedo_aovs)]

# Returns the groups of the specified optional AOVs that the given AOVs include only a part of
def get_partial_aov_groups(optional_aovs, aovs):
  return [group for group in get_optional_aov_groups(optional_aovs)
          if not (aovs.isdisjoint(group) or aovs.issuperset(group))]

# Returns the config filename in a directory
def get_config_filename(dir):
  return os.path.join(dir, 'config.json')

# Loads the config from a directory
def load_config(dir):
  # Convert lists to sets for some keys
  def _decode_config_sets(cfg):
    result = {}
    for key, value in cfg.items():
      if key in {'aovs', 'input_aovs', 'target_aovs', 'optional_aovs'}:
        result[key] = set(value)
      else:
        result[key] = value
    return result

  filename = get_config_filename(dir)
  cfg = _decode_config_sets(load_json(filename))
  return argparse.Namespace(**cfg)

# Saves the config to a directory
def save_config(dir, cfg):
  # Convert sets to lists
  def _encode_config_sets(obj):
    result = {}
    for key, value in obj.items():
      if isinstance(value, set):
        result[key] = list(value)
      else:
        result[key] = value
    return result

  filename = get_config_filename(dir)
  save_json(filename, _encode_config_sets(vars(cfg)))

# Parses the config from the command line arguments
def parse_args(cmd=None, description=None):
  def get_default_device():
    if torch.cuda.is_available():
      return 'cuda'
    elif torch.backends.mps.is_available():
      return 'mps'
    else:
      return 'cpu'

  if cmd is None:
    cmd, _ = os.path.splitext(os.path.basename(sys.argv[0]))

  parser = argparse.ArgumentParser(description=description)
  parser.usage = '\rIntel(R) Open Image Denoise - Training\n' + parser.format_usage()
  advanced = parser.add_argument_group('optional advanced arguments')

  parser.add_argument('--config', '-c', type=str, help='load configuration from JSON file (overrides command-line arguments)')

  if cmd in {'preprocess', 'train'}:
    parser.add_argument('--aovs', '-a', type=str, nargs='+', required=True, metavar='AOV',
                        choices=['col', 'sh1', 'alb', 'dalb', 'salb', 'nrm', 'z', 'rgh', 'mvb', 'mvzb', 'mvf',
                                 'docb', 'docf'],
                        help='set of input AOVs, and of AOVs that only the target images have (docb, docf); '
                             'choices: %(choices)s')
    parser.add_argument('--clean_aux', action='store_true',
                        help='train with noise-free (reference) auxiliary AOVs')
    parser.add_argument('--preproc_dir', '-P', type=str, default='preproc',
                        help='directory of preprocessed datasets')
    parser.add_argument('--num_timesteps', '--timesteps', '-t', type=int, default=1,
                        help='number of frames to use per training step')
    advanced.add_argument('--tile_size', '-T', type=int, default=256,
                          help='size of the cropped image tiles')

  if cmd in {'preprocess', 'infer'}:
    parser.add_argument('--data', '-d', type=str, nargs='+', required=True,
                        help='list of input datasets')
    parser.add_argument('--data_dir', '-D', type=str, default='data',
                        help='directory of datasets (e.g. training, validation, test)')

  if cmd in {'preprocess', 'train', 'infer', 'export', 'visualize'}:
    parser.add_argument('--results_dir', '-R', type=str, default='results',
                        help='directory of training results')

  if cmd in {'train', 'infer', 'export', 'visualize'}:
    parser.add_argument('--result', '-r', type=str, required=(not cmd in {'train'}),
                        help='name of the training result')

  if cmd in {'preprocess', 'train', 'infer'}:
    parser.add_argument('--aux_results', type=str, nargs='*', default=[],
                        help='prefilter auxiliary AOVs using the specified training results')

  if cmd in {'train', 'infer', 'export'}:
    parser.add_argument('--num_epochs', '--epochs', '-e', type=int,
                        default=(100 if cmd == 'train' else None),
                        help='number of training epochs')

  if cmd in {'preprocess'}:
    parser.add_argument('--input_variant', '-i', type=str, default='',
                        help='input image variants to use as a regular expression, e.g. 20x (default: none)')
    parser.add_argument('--first_frame_only', action='store_true',
                        help='include only the first frame of each sequence (requires num_timesteps 1)')
    parser.add_argument('--output', '-o', type=str, nargs='*',
                        help='names of the preprocessed output datasets')
    parser.add_argument('--num_workers', '--workers', '-j', type=int, default=8,
                        help='number of worker processes per device')

  if cmd in {'train'}:
    parser.add_argument('--num_valid_epochs', '--valid_epochs', type=int, default=5,
                        help='perform validation every this many epochs')
    parser.add_argument('--num_save_epochs', '--save_epochs', type=int, default=5,
                        help='save checkpoints every this many epochs')
    parser.add_argument('--lr', '--learning_rate', type=float,
                        help='initial learning rate')
    parser.add_argument('--max_lr', '--max_learning_rate', type=float,
                        help='maximum learning rate')
    parser.add_argument('--lr_warmup', '--learning_rate_warmup', type=float, default=0.25,
                        help='the percentage of the cycle spent increasing the learning rate (warm-up)')
    parser.add_argument('--compile', type=str,
                        choices=['off', 'default', 'reduce-overhead', 'max-autotune'],
                        help='improve performance with JIT compilation')

  if cmd in {'train'}:
    parser.add_argument('--data', '-d', type=str, nargs='+', required=True,
                        help='training and optional validation datasets')
    parser.add_argument('--optional_aovs', type=str, nargs='*', default=[],
                        help='auxiliary AOVs that inference may leave out, of which a random subset is '
                             'missing in some of the training samples')
    parser.add_argument('--optional_aov_prob', type=float, default=0.1,
                        help='probability of a training sample missing some of the optional AOVs')
    parser.add_argument('--filter', '-f', type=str,
                        choices=['RT', 'RTLightmap'],
                        help='filter to train (determines some default arguments)')
    parser.add_argument('--quality', '-q', type=str,
                        choices=['balanced'],
                        default='balanced',
                        help='filter quality (determines some default arguments')
    parser.add_argument('--batch_size', '-b', type=int, default=16,
                        help='mini-batch size (total batch size of all devices)')
    parser.add_argument('--num_loaders', '--loaders', '-j', type=int, default=4,
                        help='number of data loader threads per device')
    parser.add_argument('--quantization', '-Q', type=str,
                        choices=['off', 'int8', 'int4'],
                        default='int8',
                        help='quantization method')
    parser.add_argument('--precision', type=str, choices=['fp32', 'mixed'],
                        help='training precision')
    advanced.add_argument('--model', '-m', type=str,
                          choices=['kpunet'],
                          help='network model')
    advanced.add_argument('--transfer', '-x', type=str,
                          choices=['linear', 'srgb', 'pu', 'log'],
                          help='transfer function')
    advanced.add_argument('--spatial_loss', type=str,
                          choices=['l1', 'mape', 'smape', 'l2', 'ssim', 'msssim', 'l1_msssim', 'l1_grad'],
                          default='l1_msssim',
                          help='spatial loss function')
    advanced.add_argument('--msssim_weights', type=float, nargs='*',
                          help='MS-SSIM scale weights')
    advanced.add_argument('--seed', '-s', type=int,
                          help='seed for random number generation')
    advanced.add_argument('--io',
                          choices=['auto', 'cached', 'direct'],
                          default='auto',
                          help='use cached or direct I/O (can be much faster for huge datasets)')

  if cmd in {'infer', 'compare_image'}:
    parser.add_argument('--metric', '-M', type=str, nargs='*',
                        choices=['psnr', 'mse', 'ssim', 'msssim', 'flip'],
                        default=['psnr', 'ssim', 'flip'],
                        help='metrics to compute')

  if cmd in {'infer'}:
    parser.add_argument('--upscale', type=float, default=1.0,
                        help='upscale factor for output images')
    parser.add_argument('--aovs', '-a', type=str, nargs='+', metavar='AOV',
                        help='set of AOVs of the input images, which may lack optional AOVs of the result '
                             '(default: all input AOVs of the result)')
    parser.add_argument('--output', '-o', type=str,
                        help='suffix of the output image names')
    parser.add_argument('--output_dir', '-O', type=str, default='infer',
                        help='directory of output images')
    parser.add_argument('--format', '-F', type=str, nargs='*', default=['exr'],
                        help='output image formats')
    parser.add_argument('--save_all', action='store_true',
                        help='save input and target images too')
    parser.add_argument('--compile', type=str,
                        choices=['off', 'default'],
                        help='improve performance with JIT compilation')

  if cmd in {'export'}:
    parser.add_argument('target', type=str, nargs='?',
                        choices=['weights', 'package', 'onnx', 'onnx_noparams'], default='weights',
                        help='what to export')
    parser.add_argument('--output', '-o', type=str,
                        help='output file')

  if cmd in {'convert_image', 'split_exr'}:
    parser.add_argument('input', type=str,
                        help='input image')

  if cmd in {'compare_image'}:
    parser.add_argument('input', type=str, nargs=2,
                        help='input images')

  if cmd in {'convert_image'}:
    parser.add_argument('output', type=str,
                        help='output image')

  if cmd in {'infer', 'convert_image', 'compare_image'}:
    parser.add_argument('--exposure', '-E', type=float, default=None,
                        help='linear exposure scale for HDR image')

  if cmd in {'split_exr'}:
    parser.add_argument('--layer', type=str,
                        help='name of the image layer')

  if cmd in {'preprocess', 'train', 'infer', 'export'}:
    parser.add_argument('--device', '--dev', type=str,
                        choices=['cpu', 'cuda', 'mps'], default=get_default_device(),
                        help='type of device(s) to use')
    parser.add_argument('--device_id', '-k', type=int, default=0,
                        help='ID of the first device to use')
    parser.add_argument('--num_devices', '-n', type=int, default=1,
                        help='number of devices to use (with IDs device_id .. device_id+num_devices-1)')
    advanced.add_argument('--deterministic', '--det', action='store_true',
                          default=(cmd in {'preprocess', 'infer', 'export'}),
                          help='makes computations deterministic (slower performance)')
    advanced.add_argument('--debug', action='store_true',
                          help='debug mode (e.g. detect anomalies/NaNs)')

  cfg = parser.parse_args()

  # Load and apply configuration from file if specified
  if cfg.config is not None:
    cfg_dict = vars(cfg)
    cfg_dict.update(load_json(cfg.config))
    cfg = argparse.Namespace(**cfg_dict)

  if cmd in {'preprocess', 'train'}:
    # Check the auxiliary AOV settings
    if cfg.clean_aux and cfg.aux_results:
      parser.error('clean_aux and aux_results cannot be used together')

    # Convert list of AOVs to a set and get the main AOV
    cfg.aovs = set(cfg.aovs)
    main_aov = get_main_aov(cfg.aovs)

    # The diffuse and specular albedos are auxiliary AOVs only together: one of them alone can only be
    # the main AOV
    if len(get_split_albedo_aovs(cfg.aovs - {main_aov})) == 1:
      parser.error('AOVs that can only be specified together: dalb salb')

  if cmd == 'preprocess':
    # Check the frame selection
    if cfg.first_frame_only and cfg.num_timesteps != 1:
      parser.error('first_frame_only requires num_timesteps to be 1')
  elif cmd == 'train':
    # Check the batch size
    if cfg.batch_size % cfg.num_devices != 0:
      parser.error('batch_size is not divisible by num_devices')

    # Check the optional AOVs
    cfg.optional_aovs = set(cfg.optional_aovs)
    supported_aovs = get_optional_aovs(cfg.aovs, cfg.num_timesteps > 1)
    invalid_aovs = cfg.optional_aovs - supported_aovs
    if invalid_aovs:
      parser.error('AOVs that cannot be optional: ' + ' '.join(sorted(invalid_aovs)))
    partial_groups = get_partial_aov_groups(supported_aovs, cfg.optional_aovs)
    if partial_groups:
      parser.error('AOVs that can only be optional together: ' + ' '.join(sum(partial_groups, [])))
    if not 0. <= cfg.optional_aov_prob <= 1.:
      parser.error('optional_aov_prob is not a probability')

    # Set the default result name (generated)
    if cfg.result is None:
      cfg.result = WORKER_UID

    # Check the filter
    if cfg.filter is None:
      warning('filter not specified, using generic default arguments')

    # Set the default transfer function
    if cfg.transfer is None:
      if main_aov == 'col':
        cfg.transfer = 'log' if cfg.filter == 'RTLightmap' else 'pu'
      elif main_aov in {'alb', 'dalb', 'salb'}:
        cfg.transfer = 'srgb'
      elif main_aov == 'z':
        cfg.transfer = 'log'
      else:
        cfg.transfer = 'linear'

    # Set the model
    if cfg.model is None:
      cfg.model = 'kpunet'

    # Set the default MS-SSIM weights
    if cfg.msssim_weights is None:
      if cfg.filter == 'RT':
        cfg.msssim_weights = [0.2, 0.2, 0.2, 0.2, 0.2]

    # Set the default training precision
    if cfg.precision is None:
      cfg.precision = 'mixed' if cfg.device == 'cuda' else 'fp32'

    # Set the default maximum learning rate
    if cfg.max_lr is None:
      cfg.max_lr = 3.125e-6 * cfg.batch_size

    # Set the compile mode
    if cfg.compile is None and cfg.device == 'cuda':
      if version.parse(torch.__version__) >= version.parse('2.4.0'):
        cfg.compile = 'reduce-overhead'
      else:
        cfg.compile = 'default' # https://github.com/pytorch/pytorch/issues/128218
    elif cfg.compile == 'off':
      cfg.compile = None
  elif cmd == 'infer':
    # Set the compile mode
    if cfg.compile is None:
      cfg.compile = 'default'
    elif cfg.compile == 'off':
      cfg.compile = None

  # Print PyTorch version
  print('PyTorch:', torch.__version__)

  return cfg