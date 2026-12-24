## Copyright 2018 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import os
from glob import glob
from collections import defaultdict
import re

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, RandomSampler, Sampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler

from config import *
from util import *
from image import *
from color import *
from geometry import *
import tza
import package

# Channels that preprocessed datasets store in FP32 instead of FP16: the linear depth, whose range and
# precision FP16 does not have
FP32_CHANNELS = {'z'}

# Returns the ordered list of channel names for the specified AOVs
def get_aov_channels(aovs, target='dataset'):
  assert target in {'dataset', 'model'}
  channels = []

  if 'col' in aovs:
    channels += ['col.r', 'col.g', 'col.b']
  if 'sh1' in aovs:
    if target == 'model':
      channels += ['sh1.r', 'sh1.g', 'sh1.b']
    else:
      channels += ['sh1x.r', 'sh1x.g', 'sh1x.b', 'sh1y.r', 'sh1y.g', 'sh1y.b', 'sh1z.r', 'sh1z.g', 'sh1z.b']
  if 'alb' in aovs:
    channels += ['alb.r', 'alb.g', 'alb.b']
  if 'dalb' in aovs:
    channels += ['dalb.r', 'dalb.g', 'dalb.b']
  if 'salb' in aovs:
    channels += ['salb.r', 'salb.g', 'salb.b']
  if 'nrm' in aovs:
    channels += ['nrm.x', 'nrm.y', 'nrm.z']
  if 'rgh' in aovs:
    channels += ['rgh']
  if 'z' in aovs:
    channels += ['z']

  if 'mvb' in aovs:
    channels += ['mvb.x', 'mvb.y']
  if 'mvzb' in aovs:
    channels += ['mvzb.x', 'mvzb.y', 'mvzb.z']
  if 'mvf' in aovs:
    channels += ['mvf.x', 'mvf.y']

  if 'docb' in aovs:
    channels += ['docb']
  if 'docf' in aovs:
    channels += ['docf']

  return channels

def get_model_aov_channels(aovs):
  return get_aov_channels(aovs, target='model')

# Returns the indices of the specified channels in the list of all channels
def get_channel_indices(channels, all_channels):
  return [all_channels.index(ch) for ch in channels]

# Returns the channel indices for each AOV in a dictionary
def get_channel_indices_by_aov(aovs, all_aovs=None, target='dataset'):
  all_channels = get_aov_channels(aovs if all_aovs is None else all_aovs, target)
  return {aov: get_channel_indices(get_aov_channels([aov], target), all_channels) for aov in aovs}

def get_model_channel_indices_by_aov(aovs, all_aovs=None):
  return get_channel_indices_by_aov(aovs, all_aovs, target='model')

# Returns the data types that preprocessed datasets store the channels of the specified AOVs with
def get_channel_dtypes(aovs):
  return [torch.float32 if channel in FP32_CHANNELS else torch.float16 for channel in get_aov_channels(aovs)]

# Returns an image (CHW) with the specified AOVs packed for a preprocessed dataset: every channel
# becomes a channel of bytes for each byte of its values, from the lowest to the highest. The low
# bytes are close to noise and the high ones are not, so they compress much better apart.
def pack_image(image, aovs):
  assert len(image) == len(get_aov_channels(aovs))
  packed = []
  for values, dtype in zip(image, get_channel_dtypes(aovs)):
    data = torch.nan_to_num(values.to(dtype)).contiguous().view(torch.uint8) # the bytes of each value
    packed += [data[:, i::dtype.itemsize] for i in range(dtype.itemsize)]
  return torch.stack(packed)

# Returns AOVs of a packed image (DCHW, D = time) that has the specified AOVs, given their channel
# indices among the channels of those AOVs
def unpack_image(image, aovs, channel_indices):
  dtypes = get_channel_dtypes(aovs)
  sizes  = [dtype.itemsize for dtype in dtypes]
  starts = [sum(sizes[:index]) for index in range(len(sizes))] # first channel of bytes of each channel

  record = {}
  for aov, indices in channel_indices.items():
    # Interleave the bytes of the values, which have the same data type in all channels of an AOV
    dtype, size = dtypes[indices[0]], sizes[indices[0]]
    assert all(dtypes[index] == dtype for index in indices)
    values = image.new_empty(image.shape[0], len(indices), *image.shape[2:], size)
    for i, index in enumerate(indices):
      for j in range(size):
        values[:, i, ..., j] = image[:, starts[index] + j]
    record[aov] = values.view(dtype).squeeze(-1)
  return record

# Joins a directory path and an image name (format string, e.g. 'image%s.01') into an image name
def join_image_name(dir, name):
  return os.path.join(dir.replace('%', '%%'), name) # escape for string formatting

# Returns the filename of an image AOV extension (name is a format string, e.g. 'image%s.01'),
# falling back to the legacy 'hdr' extension if no 'col' color file exists
def get_image_aov_filename(name, aov_ext):
  filename = name % ('.' + aov_ext) + '.exr'
  if aov_ext == 'col' and not package.isfile(filename):
    legacy_filename = get_image_aov_filename(name, 'hdr')
    if package.isfile(legacy_filename):
      filename = legacy_filename
  return filename

# Checks whether the specified image AOVs files exist (name is a format string, e.g. 'image%s.01')
def image_aovs_exist(name, aovs):
  aov_exts = aovs.copy()
  if 'sh1' in aov_exts:
    aov_exts.remove('sh1')
    aov_exts |= {'sh1x', 'sh1y', 'sh1z'}
  if 'mvzb' in aov_exts:
    aov_exts.remove('mvzb')
    aov_exts |= {'mvb'}
  return all([package.isfile(get_image_aov_filename(name, aov_ext)) for aov_ext in aov_exts])

# Returns the AOV an image represents given its filename
def get_aov_from_filename(filename):
  filename_split = filename.rsplit('.', 3)
  if len(filename_split) == 1:
    return 'srgb' # no format extension, assume sRGB
  else:
    format_ext = filename_split[-1].lower()
    if format_ext in {'exr', 'pfm', 'phm', 'hdr'}:
      # Identify the AOV extension, ignore the optional frame number
      if len(filename_split) >= 3 and not filename_split[-2].isdecimal():
        aov = filename_split[-2]
      elif len(filename_split) >= 4 and not filename_split[-3].isdecimal():
        aov = filename_split[-3]
      else:
        return 'col' # no AOV extension, assume HDR color

      if aov in {'sh1x', 'sh1y', 'sh1z'}:
        aov = 'sh1'
      elif aov == 'hdr':
        aov = 'col' # legacy extension of the color AOV
      return aov
    else:
      return 'srgb' # assume sRGB

# Returns the image name of an image file (format string, e.g. 'image%s.01' for 'image.col.01.exr'),
# whose AOV extension is a placeholder, added at the end if the file has none
def get_image_name_from_filename(filename):
  dir, basename = os.path.split(filename)
  basename_split = basename.replace('%', '%%').rsplit('.', 3)
  if len(basename_split) > 1:
    basename_split.pop() # remove the format extension
  aov_ext_idx = max([i for i in range(1, len(basename_split)) if not basename_split[i].isdecimal()],
                    default=len(basename_split))
  name = '.'.join(basename_split[:aov_ext_idx]) + '%s' + \
         ''.join('.' + part for part in basename_split[aov_ext_idx+1:])
  return join_image_name(dir, name)

# Loads image AOVs in EXR format as a single tensor, where name is a format string returned by
# get_image_sample_groups() (e.g. 'image%s.01'), and returns the concatenated image and the number
# of channels loaded per AOV
def load_image_aovs(name, aovs, metadata=None, device=None):
  images = []
  num_channels = {}

  # Loads an AOV extension of the image, and returns it with its number of channels
  def load_aov(aov_ext, **kwargs):
    return load_image(get_image_aov_filename(name, aov_ext), device=device, **kwargs)

  # HDR color
  if 'col' in aovs:
    color, num_channels['col'] = load_aov('col', num_channels=3)
    color = torch.clamp(color, min=0.)
    images.append(color)

  # SH L1 color coefficients
  if 'sh1' in aovs:
    sh1x, num_channels['sh1x'] = load_aov('sh1x', num_channels=3)
    sh1y, num_channels['sh1y'] = load_aov('sh1y', num_channels=3)
    sh1z, num_channels['sh1z'] = load_aov('sh1z', num_channels=3)

    for sh1 in [sh1x, sh1y, sh1z]:
      # Clip to [-1..1] range (coefficients are assumed to be normalized)
      sh1 = torch.clamp(sh1, min=-1., max=1.)

      # Transform to [0..1] range
      sh1 = sh1 * 0.5 + 0.5

      images.append(sh1)

  # Albedo
  if 'alb' in aovs:
    albedo, num_channels['alb'] = load_aov('alb', num_channels=3)
    albedo = torch.clamp(albedo, min=0., max=1.)
    images.append(albedo)

  # Diffuse albedo
  if 'dalb' in aovs:
    diff_albedo, num_channels['dalb'] = load_aov('dalb', num_channels=3)
    diff_albedo = torch.clamp(diff_albedo, min=0., max=1.)
    images.append(diff_albedo)

  # Specular albedo
  if 'salb' in aovs:
    spec_albedo, num_channels['salb'] = load_aov('salb', num_channels=3)
    spec_albedo = torch.clamp(spec_albedo, min=0., max=1.)
    images.append(spec_albedo)

  # Normal
  if 'nrm' in aovs:
    normal, num_channels['nrm'] = load_aov('nrm', num_channels=3, pad_channels=False)
    normal = torch.clamp(normal, min=-1., max=1.)

    # Transform to [0..1] range
    normal = normal * 0.5 + 0.5

    images.append(normal)

  # Roughness
  if 'rgh' in aovs:
    roughness, num_channels['rgh'] = load_aov('rgh', num_channels=1)
    roughness = torch.clamp(roughness, min=0., max=1.)
    images.append(roughness)

  # Linear depth
  if 'z' in aovs:
    depth, num_channels['z'] = load_aov('z', num_channels=1)

    # The depth of an auxiliary AOV that is not positive is invalid (also NaN, which loading has replaced
    # with zero): it becomes the largest finite value, like the infinite depth that the sky may have,
    # which loading has replaced with it as well
    if get_main_aov(aovs) != 'z':
      depth = torch.where(depth > 0., depth, torch.finfo(depth.dtype).max)

    images.append(depth)

  # Motion vectors, with the optional per-axis scale applied to the x/y components
  def load_motion(aov_ext, num_channels):
    mv, n = load_aov(aov_ext, num_channels=num_channels, pad_channels=False)
    if metadata is not None and 'motion_scale' in metadata:
      mv[:2] *= torch.tensor(metadata['motion_scale'], device=mv.device).view(2, 1, 1)
    return mv, n

  if 'mvb' in aovs:
    mvb, num_channels['mvb'] = load_motion('mvb', 2)
    images.append(mvb)

  if 'mvzb' in aovs:
    mvzb, num_channels['mvzb'] = load_motion('mvb', 3)
    images.append(mvzb)

  if 'mvf' in aovs:
    mvf, num_channels['mvf'] = load_motion('mvf', 2)
    images.append(mvf)

  # Disocclusion masks: the fraction of each pixel that the previous (docb) or the next (docf) frame
  # also sees, which is 0 if the pixel is disoccluded or off screen there
  def load_disocclusion(aov_ext):
    mask, n = load_aov(aov_ext, num_channels=1)
    return torch.clamp(mask, min=0., max=1.), n

  if 'docb' in aovs:
    docb, num_channels['docb'] = load_disocclusion('docb')
    images.append(docb)

  if 'docf' in aovs:
    docf, num_channels['docf'] = load_disocclusion('docf')
    images.append(docf)

  # Concatenate all AOV tensors into a single tensor
  return torch.cat(images, dim=0), num_channels

# The values of the auxiliary AOVs in the background of the training images, where there is no surface,
# as load_image_aovs() returns them: no albedo but a specular albedo of 0.5, a zero normal, no roughness
# and infinite depth. An optional AOV that is missing has these values in the whole image.
MISSING_AOV_VALUES = {
  'alb':  0.,
  'dalb': 0.,
  'salb': 0.5,
  'nrm':  0.5,
  'rgh':  0.,
  'z':    torch.finfo(torch.float32).max,
}

# Returns the image of a missing optional AOV, with the size, data type and device of another image
# (..., C, H, W)
def get_missing_aov_image(aov, image):
  shape = (*image.shape[:-3], len(get_aov_channels([aov])), *image.shape[-2:])
  return image.new_full(shape, MISSING_AOV_VALUES[aov])

# Gets the jitter offset [-0.5..0.5] from the image metadata JSON
def _get_jitter_offset_from_json(json):
  if 'jitterOffset' in json:
    return json['jitterOffset']
  # FIXME: remove
  elif 'jitter' in json:
    # Convert absolute jitter positions [0..1] to offsets [-0.5..0.5]
    jitter = json['jitter']
    return [0.5 - jitter[0], 0.5 - jitter[1]]
  else:
    return None

# Loads image metadata in JSON format if it exists, where name is optionally a format string
# returned by get_image_sample_groups() (e.g. 'image%s.01'),
def load_image_metadata(name):
  if '%s' in name:
    name = name % ''
  name += '.json'
  if not package.isfile(name):
    return {}

  json = load_json(name)
  metadata = {}

  metadata['exposure'] = json.get('exposure')
  metadata['jitter_offset'] = _get_jitter_offset_from_json(json)
  metadata['motion_scale']  = json.get('motionScale')

  return {k: v for k, v in metadata.items() if v is not None} # remove None values

# Loads the image AOVs and metadata as a dictionary of tensors, which can be directly
# passed to a model
def load_image_record(name, aovs, device=None):
  metadata = load_image_metadata(name)
  image, num_channels = load_image_aovs(name, aovs, metadata=metadata, device=device)

  # Split the AOVs into separate NCHW tensors
  channel_indices_by_aov = get_channel_indices_by_aov(aovs)
  record = {aov: image[channel_indices_by_aov[aov]].unsqueeze(0) for aov in aovs}
  record['num_channels'] = num_channels

  # Convert the metadata to tensors
  for key, value in metadata.items():
    value = torch.tensor(value, dtype=torch.float32, device=device)
    if key == 'jitter_offset':
      value = value.reshape((2, 1, 1))
    record[key] = value.unsqueeze(0) # add batch dimension

  return record

# Returns a dataset directory path
def get_data_dir(cfg, name):
  return os.path.join(cfg.data_dir, name)

# Returns the groups of image samples of the images directly in a subdirectory of a dataset directory
def _get_subdir_image_sample_groups(dir, subdir, input_aovs, target_aovs, target_required, input_variant):
  # The image filenames are relative to the dataset directory
  image_filenames = package.list_files(subdir, '*.*.exr')
  subdir_name = os.path.relpath(subdir, dir)
  if subdir_name != os.curdir:
    image_filenames = [os.path.join(subdir_name, filename) for filename in image_filenames]

  # Group the images by name, variant (e.g. samples per pixel), and frame number
  image_groups = defaultdict(lambda: defaultdict(dict))

  for filename in image_filenames:
    # Process the image filename
    filename_split = filename.rsplit('.', 3)
    group_name = filename_split[0]

    # Identify the AOV extension and the optional frame number
    aov_ext_idx = None
    frame = -1
    for i in range(1, len(filename_split)-1):
      if filename_split[i].isdecimal():
        frame = int(filename_split[i])
      else:
        aov_ext_idx = i
    if aov_ext_idx is None:
      continue # skip image with missing AOV extension

    # The image name is a format string which can be passed to load_image_aovs()
    # Replace the AOV extension with a placeholder, remove the format extension ('exr'), and
    # escape the rest for string formatting
    image_name = filename_split[0].replace('%', '%%')
    for i in range(1, len(filename_split)-1):
      image_name += '%s' if i == aov_ext_idx else ('.' + filename_split[i].replace('%', '%%'))

    # Identify the variant (samples per pixel, scaling factor, etc.)
    if '_' in group_name:
      prefix, suffix = group_name.rsplit('_', 1)
      if '-' in suffix: # e.g., '1024spp-20x'
        suffix1, suffix2 = suffix.split('-', 1)
      else:
        suffix1, suffix2 = suffix, ''

      # Get the samples per pixel
      if suffix1.lower().endswith('spp') and suffix1[:-3].isdecimal():
        group_name, variant = prefix, (int(suffix1[:-3]), suffix, suffix2)
      elif suffix1.lower() in {'in', 'input'}:
        group_name, variant = prefix, (0, suffix, suffix2)
      elif suffix1.lower() in {'ref', 'reference', 'gt', 'target'}:
        group_name, variant = prefix, (float('inf'), suffix, suffix2)
      else:
        variant = (0, '', '')
    else:
      variant = (0, '', '')

    image_groups[group_name][variant][frame] = image_name

  # Make sorted image sample (inputs + target sequences) groups
  image_sample_groups = []

  for group_name, seqs in sorted(image_groups.items()):
    # Sort the sequences by variant (samples per pixel, ...)
    seqs = sorted(seqs.items())

    # The sequence with the highest samples per pixel is the target
    if len(seqs) > 1:
      input_seqs, target_seq = seqs[:-1], seqs[-1]
    else:
      input_seqs, target_seq = seqs, None # no target

    # Filter the input sequences by variant
    input_seqs = [(var, seq) for var, seq in input_seqs if re.fullmatch(input_variant, var[-1])]

    # Keep only the input sequences with the required AOVs
    if target_seq:
      target_seq = target_seq[1] # remove the variant
      target_frames = target_seq.keys() # set of target frame numbers
      target_seq = [img for _, img in sorted(target_seq.items())] # target images sorted by frame

      # Check whether the target sequence has all required AOVs
      if not all([image_aovs_exist(join_image_name(dir, img), target_aovs) for img in target_seq]):
        target_seq = None # target is invalid

    if target_required and not target_seq:
      continue # skip group with no target

    final_input_seqs = []
    final_input_strata = []
    spp_strata = {}

    for (spp, _, _), input_seq in input_seqs:
      input_frames = input_seq.keys() # set of input frame numbers
      input_seq = [img for _, img in sorted(input_seq.items())] # input images sorted by frame

      # Check whether the input sequence has all required AOVs
      if not all([image_aovs_exist(join_image_name(dir, img), input_aovs) for img in input_seq]):
        continue # skip input with missing AOVs

      # Check whether the input sequence has the same frames as the target sequence
      if target_seq and input_frames != target_frames:
        continue # skip input with different frames than the target

      final_input_seqs.append(input_seq)

      # The input sequences with the same samples per pixel are variants of each other
      final_input_strata.append(spp_strata.setdefault(spp, len(spp_strata)))

    if final_input_seqs:
      image_sample_groups.append((group_name, final_input_seqs, target_seq, final_input_strata))

  return image_sample_groups

# Returns groups of image samples (input and target images at different SPPs) as
# a list of (group name, list of input names, target name, list of input strata): the inputs with the
# same stratum are variants of each other (e.g. scaling factors)
def get_image_sample_groups(dir, input_aovs, target_aovs=None, target_required=True,
                            input_variant='', progress=False):
  if target_aovs is None:
    target_aovs = [get_main_aov(input_aovs)]

  # Gather the groups of each directory separately, as all images of a group are in the same one
  subdirs = package.find_dirs(dir)
  if progress:
    progress_bar = ProgressBar(len(subdirs), 'Finding files')

  image_sample_groups = []
  for subdir in subdirs:
    image_sample_groups += _get_subdir_image_sample_groups(dir, subdir, input_aovs, target_aovs,
                                                           target_required, input_variant)
    if progress:
      progress_bar.next()
  if progress:
    progress_bar.finish()

  return sorted(image_sample_groups, key=lambda group: group[0])

# Transforms an AOV image to another AOV type
def transform_aov(image, input_aov, output_aov, exposure=1.):
  if output_aov == 'srgb':
    if input_aov == 'col':
      image = tonemap(image * exposure)
    if input_aov in {'col', 'alb', 'dalb', 'salb'}:
      image = srgb_forward(image)
    elif input_aov in {'nrm', 'sh1'}:
      # Transform [-1, 1] -> [0, 1]
      image = image * 0.5 + 0.5
  return image

# Sampler that draws one sample of each stratum per epoch, cycling through the samples of a stratum in
# a random order, which is shuffled for every cycle. It does not depend on the random seed: with the
# same list of strata it is the same in every run, on all devices and after resuming. The specified
# sampler gives the order of the strata. The epochs are counted from 1.
class StratifiedSampler(Sampler):
  def __init__(self, strata, sampler):
    self.strata = strata
    self.sampler = sampler
    self.generator = torch.Generator()
    self.epoch = 1

  def set_epoch(self, epoch):
    self.epoch = epoch
    if isinstance(self.sampler, DistributedSampler):
      self.sampler.set_epoch(epoch)

  def __len__(self):
    return len(self.sampler)

  def __iter__(self):
    for index in self.sampler:
      stratum = self.strata[index]
      # The order depends only on the stratum and on which of its cycles the epoch belongs to
      cycle, i = divmod(self.epoch - 1, len(stratum))
      self.generator.manual_seed(cycle * len(self.strata) + index)
      yield stratum[torch.randperm(len(stratum), generator=self.generator)[i]]

# Returns a data loader and its sampler for the specified dataset. If the strata of its samples are
# specified, only one sample of each stratum is drawn per epoch, which the sampler has to be told with
# set_epoch().
def get_data_loader(rank, cfg, dataset, shuffle=False, strata=None):
  # The sampler draws the samples or, if specified, the strata
  source = dataset if strata is None else strata
  if cfg.num_devices > 1:
    sampler = DistributedSampler(source,
                                 num_replicas=cfg.num_devices,
                                 rank=rank,
                                 shuffle=shuffle)
  elif strata is not None:
    sampler = RandomSampler(source) if shuffle else SequentialSampler(source)
  else:
    sampler = None

  if strata is not None:
    sampler = StratifiedSampler(strata, sampler)

  loader = DataLoader(dataset,
                      batch_size=(cfg.batch_size // cfg.num_devices),
                      sampler=sampler,
                      shuffle=(shuffle if sampler is None else False),
                      num_workers=cfg.num_loaders,
                      persistent_workers=True,
                      pin_memory=(cfg.device != 'cpu'),
                      #in_order=cfg.deterministic, # PyTorch 2.6+
                      drop_last=True)

  return loader, sampler

## -----------------------------------------------------------------------------
## Preprocessed dataset
## -----------------------------------------------------------------------------

# Version of the preprocessing, which is saved with the preprocessed datasets: only those with exactly
# this version are used. It must be increased with every change that breaks the existing preprocessed
# datasets and would not be detected otherwise.
PREPROC_VERSION = 4

# Returns the directory path of the best matching preprocessed dataset
def get_preproc_data_dir(cfg, name):
  # Get all preprocessed versions of the requested dataset
  data_dirs = sorted([f for f in glob(os.path.join(cfg.preproc_dir, name + '.*')) if os.path.isdir(f)])

  # Iterate over all dataset versions
  best_dir = None
  best_num_channels = None

  for data_dir in data_dirs:
    # Load the dataset config if it exists (ignore corrupted datasets)
    if os.path.isfile(get_config_filename(data_dir)):
      data_cfg = load_config(data_dir)

      # Backward compatibility
      if not hasattr(data_cfg, 'clean_aux'):
        data_cfg.clean_aux = False
      if not hasattr(data_cfg, 'aux_results'):
        data_cfg.aux_results = []

      # Check whether the dataset matches the requirements
      if (hasattr(data_cfg, 'preproc_version') and data_cfg.preproc_version == PREPROC_VERSION) and \
        get_main_aov(data_cfg.aovs) == get_main_aov(cfg.aovs) and \
        all(aov in data_cfg.aovs for aov in cfg.aovs) and \
        all(aov in data_cfg.target_aovs for aov in get_loss_aovs(cfg.aovs, cfg.num_timesteps > 1)) and \
        data_cfg.clean_aux == cfg.clean_aux and \
        (hasattr(data_cfg, 'tile_size') and data_cfg.tile_size == cfg.tile_size) and \
        (hasattr(data_cfg, 'num_timesteps') and data_cfg.num_timesteps == cfg.num_timesteps) and \
        (not data_cfg.aux_results if not cfg.aux_results else \
         all(r in data_cfg.aux_results for r in cfg.aux_results)) and \
        (not hasattr(data_cfg, 'transfer') or data_cfg.transfer == 'linear'):
        # Select the most recent version with the minimal amount of channels stored
        num_channels = len(get_aov_channels(data_cfg.aovs))
        if best_dir is None or num_channels <= best_num_channels:
          best_dir = data_dir
          best_num_channels = num_channels

  if best_dir is None:
    error('no matching preproccessed dataset found')
  return best_dir

class PreprocessedDataset(Dataset):
  def __init__(self, cfg, name):
    super(PreprocessedDataset, self).__init__()

    if not name:
      self.num_images = 0
      return

    # Check whether the preprocessed images have all required AOVs
    data_dir = get_preproc_data_dir(cfg, name)
    data_cfg = load_config(data_dir)

    self.tile_size = cfg.tile_size
    self.num_timesteps = cfg.num_timesteps

    # Get the AOVs
    self.aovs        = cfg.aovs
    self.main_aov    = get_main_aov(cfg.aovs)
    self.motion_aovs = get_motion_aovs(cfg.aovs)
    self.loss_aovs   = get_loss_aovs(cfg.aovs, cfg.num_timesteps > 1)
    self.input_aovs  = data_cfg.input_aovs  & cfg.aovs
    self.target_aovs = data_cfg.target_aovs & cfg.aovs
    self.clean_aux   = cfg.clean_aux and len(cfg.aovs) > 1

    # Get the AOVs of the packed images and the AOV channels
    self.packed_input_aovs      = data_cfg.input_aovs
    self.packed_target_aovs     = data_cfg.target_aovs
    self.input_channel_indices  = get_channel_indices_by_aov(self.input_aovs,  data_cfg.input_aovs)
    self.target_channel_indices = get_channel_indices_by_aov(self.target_aovs, data_cfg.target_aovs)

    # Get the image samples
    samples_filename = os.path.join(data_dir, 'samples.json')
    samples = load_json(samples_filename)
    self.num_images = len(samples)
    if self.num_images == 0:
      return

    # Open the tensor archive containing the images
    tza_filename = os.path.join(data_dir, 'images.tza')
    direct_io = cfg.io in {'direct', 'auto'} # FIXME: use cached if the dataset fits into memory
    self.images = tza.Reader(tza_filename, direct_io=direct_io)

    # Keep the samples in shared tensors, which DataLoader workers share instead of duplicating Python
    # objects: the indices of their input and target images in the archive, and their strata in the
    # precision of the parsed values
    indices = self.images.get_indices()
    try:
      self.image_indices = torch.tensor([(indices[sample['input']], indices[sample['target']])
                                         for sample in samples], dtype=torch.int32).share_memory_()
      self.sample_strata = torch.tensor([sample['stratum'] for sample in samples]).share_memory_()
      valid = self.sample_strata.dtype == torch.int64 and self.sample_strata.dim() == 1
    except (KeyError, TypeError, ValueError, RuntimeError):
      valid = False
    if not valid:
      error(f'preprocessed dataset {data_dir} has invalid samples, preprocess it again')
    del indices

    # Check whether all images have the required number of timesteps (DCHW layout, D = time)
    input_shapes  = set(self.images.get_shapes(self.image_indices[:, 0]))
    target_shapes = set(self.images.get_shapes(self.image_indices[:, 1]))
    if any(shape[0] != self.num_timesteps for shape in input_shapes | target_shapes):
      error(f'preprocessed dataset {data_dir} has samples with a different number of timesteps than '
            f'{self.num_timesteps}, preprocess it again')

    # Check whether all images have the channels of the bytes of their AOVs
    input_channels  = sum(dtype.itemsize for dtype in get_channel_dtypes(data_cfg.input_aovs))
    target_channels = sum(dtype.itemsize for dtype in get_channel_dtypes(data_cfg.target_aovs))
    if any(shape[1] != input_channels for shape in input_shapes) or \
       any(shape[1] != target_channels for shape in target_shapes):
      error(f'preprocessed dataset {data_dir} has images in an unsupported format, preprocess it again')

    # Load the image metadata into shared float32 tensors so spawned DataLoader workers share it
    self.metadata_indices = None
    self.metadata_tensors = {}
    metadata_filename = os.path.join(data_dir, 'metadata.json')
    if os.path.isfile(metadata_filename):
      self._load_metadata(metadata_filename, samples)

  # Loads metadata.json for the input sequences of the specified samples and packs each key into a
  # contiguous shared-memory float32 tensor, with the index of the entry of each sample (-1 if none)
  def _load_metadata(self, filename, samples):
    metadata = load_json(filename)
    if not metadata:
      return

    basenames = [sample['input'].split('#')[0] for sample in samples] # remove tile suffix
    entry_indices = {}
    key_indices = defaultdict(list)
    key_values  = defaultdict(list)

    unique_basenames = set(basenames)
    for name, entry in metadata.items():
      if name not in unique_basenames or not entry:
        continue
      index = len(entry_indices)
      entry_indices[name] = index
      for key, value in entry.items():
        key_indices[key].append(index)
        key_values[key].append(value)

    del metadata, unique_basenames

    self.metadata_indices = torch.tensor([entry_indices.get(name, -1) for name in basenames],
                                         dtype=torch.int32).share_memory_()

    num_entries = len(entry_indices)
    while key_values:
      key, values = key_values.popitem()
      indices = key_indices.pop(key)
      tensor = torch.tensor(values, dtype=torch.float32).share_memory_()
      if len(indices) == num_entries:
        row_indices = None
      else:
        row_indices = torch.full((num_entries,), -1, dtype=torch.int32)
        row_indices[indices] = torch.arange(len(indices), dtype=torch.int32)
        row_indices.share_memory_()
      self.metadata_tensors[key] = (tensor, row_indices)

  # Gets the input metadata for the sample with the specified index
  def _get_input_metadata(self, index):
    entry_index = -1 if self.metadata_indices is None else self.metadata_indices[index].item()
    if entry_index < 0:
      return {}

    result = {}
    for key, (values, row_indices) in self.metadata_tensors.items():
      row = entry_index if row_indices is None else row_indices[entry_index].item()
      if row < 0:
        continue
      value = values[row].clone()
      if key == 'jitter_offset':
        value = value[..., None, None] # DCHW
      elif key == 'exposure':
        value = value[..., None, None, None] # DCHW
      result[key] = value

    return result

## -----------------------------------------------------------------------------
## Training dataset
## -----------------------------------------------------------------------------

class TrainingDataset(PreprocessedDataset):
  def __init__(self, cfg, name):
    super(TrainingDataset, self).__init__(cfg, name)

    # The samples of a target with the same stratum are variants of each other, of which only one is
    # drawn per epoch
    strata = defaultdict(list)
    if self.num_images > 0:
      for index, key in enumerate(zip(self.image_indices[:, 1].tolist(), self.sample_strata.tolist())):
        strata[key].append(index)
    self.strata = list(strata.values())

    # The optional AOVs, which some of the samples miss, in the groups that are missing only together
    self.optional_aov_groups = get_optional_aov_groups(cfg.optional_aovs)
    self.optional_aov_prob   = cfg.optional_aov_prob

  def __len__(self):
    return self.num_images

  def __getitem__(self, index):
    # Get the input and target images (DCHW layout, D = time)
    input_index, target_index = self.image_indices[index].tolist()
    input_image,  _ = self.images[input_index]
    target_image, _ = self.images[target_index]
    metadata = self._get_input_metadata(index) # input metadata should match target except jitter

    # Get the size of the images
    IH, IW = input_image.shape[-2:]
    H, W = target_image.shape[-2:]
    assert H == self.tile_size and W == self.tile_size
    input_size = torch.tensor([IH, IW], dtype=torch.int32)

    # Randomly permute some channels to improve training quality
    input_channel_indices  = self.input_channel_indices.copy()
    target_channel_indices = self.target_channel_indices.copy()

    # Randomly permute the color channels
    color_aovs = self.aovs & {'col', 'alb', 'dalb', 'salb'}
    if color_aovs:
      color_order = randperm(3)
      for aov in color_aovs:
        for channel_indices in [input_channel_indices, target_channel_indices]:
          if aov in channel_indices:
            channel_indices[aov] = [channel_indices[aov][i] for i in color_order]

    # Randomly permute the L1 SH coefficients and keep only 3 of them
    if 'sh1' in self.aovs:
      sh1_order = randperm(9)[:3]
      for channel_indices in [input_channel_indices, target_channel_indices]:
        if 'sh1' in channel_indices:
          channel_indices['sh1']  = [channel_indices['sh1'][i] for i in sh1_order]

    # Randomly permute the normal channels
    if 'nrm' in self.aovs:
      normal_order = randperm(3)
      for channel_indices in [input_channel_indices, target_channel_indices]:
        if 'nrm' in channel_indices:
          channel_indices['nrm'] = [channel_indices['nrm'][i] for i in normal_order]

    # Split the input and target images by AOV
    input  = unpack_image(input_image,  self.packed_input_aovs,  input_channel_indices)
    target = unpack_image(target_image, self.packed_target_aovs, target_channel_indices)

    if self.clean_aux:
      # Move the clean auxiliary AOVs from the target to the input, except that the target keeps those
      # that the loss uses too
      for aov in (get_input_aovs(self.target_aovs) - {self.main_aov}):
        input[aov] = target[aov]
        if aov not in self.loss_aovs:
          del target[aov]

    # Some of the samples miss a random subset of the groups of optional AOVs, which is not empty: all
    # such subsets have the same probability
    if self.optional_aov_groups and rand() < self.optional_aov_prob:
      missing = randint(1, 2 ** len(self.optional_aov_groups)) # a bit for each group
      for i, group in enumerate(self.optional_aov_groups):
        if (missing >> i) & 1:
          for aov in group:
            input[aov] = get_missing_aov_image(aov, input[aov])

    # Randomly transform the tiles to improve training quality
    if rand() < 0.5:
      # Flip vertically
      for record in [input, target]:
        for aov in record:
          record[aov] = torch.flip(record[aov], dims=[2])
        for motion_aov in [aov for aov in self.motion_aovs if aov in record]:
          record[motion_aov][:, 1] = -record[motion_aov][:, 1]

      if 'jitter_offset' in metadata:
        metadata['jitter_offset'][:, 1] = -metadata['jitter_offset'][:, 1]

    if rand() < 0.5:
      # Flip horizontally
      for record in [input, target]:
        for aov in record:
          record[aov] = torch.flip(record[aov], dims=[3])
        for motion_aov in [aov for aov in self.motion_aovs if aov in record]:
          record[motion_aov][:, 0] = -record[motion_aov][:, 0]

      if 'jitter_offset' in metadata:
        metadata['jitter_offset'][:, 0] = -metadata['jitter_offset'][:, 0]

    if rand() < 0.5:
      # Transpose
      for record in [input, target]:
        for aov in record:
          record[aov] = torch.swapaxes(record[aov], 2, 3)
        for motion_aov in [aov for aov in self.motion_aovs if aov in record]:
          mv = record[motion_aov]
          record[motion_aov] = mv[:, [1, 0] + list(range(2, mv.shape[1]))] # swap x,y, keep z if present

      if 'jitter_offset' in metadata:
        metadata['jitter_offset'] = metadata['jitter_offset'][:, [1, 0]]

    # Pad the input tile to the target tile size with zeros
    padding = (0, W - IW, 0, H - IH)
    for aov in input:
      input[aov] = F.pad(input[aov], padding)

    # Return the sample
    input.update(metadata) # add metadata
    # The target isn't jittered, and the exposure is that of the input
    target.update({k: v for k, v in metadata.items() if k not in {'jitter_offset', 'exposure'}})
    sample = {'input': input, 'target': target}
    if input_size is not None:
      sample['input_size'] = input_size
    return sample


## -----------------------------------------------------------------------------
## Validation dataset
## -----------------------------------------------------------------------------

class ValidationDataset(PreprocessedDataset):
  def __init__(self, cfg, name):
    super(ValidationDataset, self).__init__(cfg, name)

  def __len__(self):
    return self.num_images

  def __getitem__(self, index):
    # Get the input and target images (DCHW layout, D = time)
    input_index, target_index = self.image_indices[index].tolist()
    input_image,  _ = self.images[input_index]
    target_image, _ = self.images[target_index]
    metadata = self._get_input_metadata(index) # input metadata should match target except jitter

    # Get the size of the images
    IH, IW = input_image.shape[-2:]
    H, W = target_image.shape[-2:]
    assert H == self.tile_size and W == self.tile_size
    input_size = torch.tensor([IH, IW], dtype=torch.int32)

    # Split the input and target images by AOV
    input  = unpack_image(input_image,  self.packed_input_aovs,  self.input_channel_indices)
    target = unpack_image(target_image, self.packed_target_aovs, self.target_channel_indices)

    if self.clean_aux:
      # Move the clean auxiliary AOVs from the target to the input, except that the target keeps those
      # that the loss uses too
      for aov in (get_input_aovs(self.target_aovs) - {self.main_aov}):
        input[aov] = target[aov]
        if aov not in self.loss_aovs:
          del target[aov]

    # Pad the input tile to the target tile size
    padding = (0, W - IW, 0, H - IH)
    for aov in input:
      input[aov] = F.pad(input[aov], padding)

    # Return the sample
    input.update(metadata) # add metadata
    # The target isn't jittered, and the exposure is that of the input
    target.update({k: v for k, v in metadata.items() if k not in {'jitter_offset', 'exposure'}})
    sample = {'input': input, 'target': target}
    if input_size is not None:
      sample['input_size'] = input_size
    return sample
