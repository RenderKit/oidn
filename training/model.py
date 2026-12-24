## Copyright 2018 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F

from filtering import *
from geometry import *
from quantization import *
from dataset import *
from color import *
from util import *

def get_model(cfg, transfer_fn=None, inference_only=False):
  type = cfg.model
  if transfer_fn is None:
    transfer_fn, _ = get_transfer_function(cfg)
  quantize = {'off': None, 'int8': 8, 'int4': 4}[cfg.quantization]
  kwargs = dict(num_timesteps=cfg.num_timesteps, quantize=quantize, inference_only=inference_only)

  if type == 'kpunet':
    return KPUNet(cfg.aovs, transfer_fn, **kwargs)
  else:
    error('invalid model')

## -----------------------------------------------------------------------------
## Network layers
## -----------------------------------------------------------------------------

# Layer normalization (over all channels and pixels of an image) that is faded out during training by
# decaying norm_weight from 1 (on) to 0 (off), so it never survives into the exported weights
class DecayedLayerNorm(nn.GroupNorm):
  def __init__(self, channels):
    super().__init__(1, channels)
    self.norm_weight = nn.Parameter(torch.tensor(1.), requires_grad=False)

  def forward(self, x):
    x_norm = super().forward(x)
    return torch.lerp(x.to(x_norm.dtype), x_norm, self.norm_weight)

# Returns the normalization of a layer. Batch norm stays on for the whole training and is folded into the
# convolution (or into the quantization scale and offset) at export time.
def get_norm(norm, channels):
  if norm == 'layer':
    return DecayedLayerNorm(channels)
  elif norm == 'batch':
    return nn.BatchNorm2d(channels)
  else:
    error('invalid normalization')

# Quantizes activations if they have a quantizer
def fake_quantize(x, quantizer):
  return x if quantizer is None else quantizer(x)

# Returns a new quantizer of activations, which are unsigned after a ReLU, or None without quantization
def new_act_quantizer(quantize):
  return LSQ(bits=quantize, is_symmetric=False) if quantize else None

# Returns the quantizer of the output of a block, or the quantizer itself if it is not a block
def as_quantizer(quantizer):
  return getattr(quantizer, 'out_quantizer', quantizer)

# The embedding MLP of the input: two normalized 1x1 convolutions with ReLU, conv_a to the hidden layer
# and conv_b to the output, which is quantized and 2x2 pixel-unshuffled. The input is not quantized, so
# neither are the weights.
class EmbedConvBlock(nn.Module):
  def __init__(
      self,
      in_channels,
      hidden_channels,
      out_channels, # before the pixel unshuffle
      norm,
      quantize):    # number of bits of the output, None for no quantization
    super().__init__()

    self.conv_a = nn.Conv2d(in_channels, hidden_channels, 1)
    self.norm_a = get_norm(norm, hidden_channels)
    self.conv_b = nn.Conv2d(hidden_channels, out_channels, 1)
    self.norm_b = get_norm(norm, out_channels)

    self.out_quantizer = new_act_quantizer(quantize)

  def forward(self, x):
    x = F.relu(self.norm_a(self.conv_a(x)))
    x = F.relu(self.norm_b(self.conv_b(x)))
    return F.pixel_unshuffle(fake_quantize(x, self.out_quantizer), 2)

# A spatial convolution, optionally followed by a per-pixel MLP and by a feature head:
#   spat_conv 3x3 convolution, normalization, ReLU
#   expd_conv 1x1 expansion to `expansion` times the channels, ReLU
#   proj_conv 1x1 projection back, plus the output of spat_conv (a residual), ReLU
#   fe_conv   1x1 convolution of the layer before it to the 2x2 pixel-shuffled features, without activation
# The 1x1 layers are not normalized, like those of a ConvNeXt block. Returns the block output, which has
# out_channels channels, and the features too if the block has a feature head. If the MLP has no
# projection, the feature head takes its place: the block output is never completed, and only the
# features are returned.
class ConvBlock(nn.Module):
  def __init__(
      self,
      in_channels,
      out_channels,
      norm,
      quantize,           # number of bits of the weights and activations, None for no quantization
      expansion=None,     # expansion of the MLP, None for no MLP
      project=True,       # whether the MLP has a projection (without it the block has no output)
      fe_channels=None,   # number of features, None for no feature head
      in_quantizer=None,  # quantizer of the input, or the block that outputs it
      out_quantizer=None, # quantizer of the output to share, or the block that owns it; None for a new one
      fe_quantizer=None): # quantizer of the features
    super().__init__()

    has_expd = expansion is not None
    has_proj = has_expd and project
    hidden_channels = out_channels * expansion if has_expd else None
    if has_expd and not has_proj and fe_channels is None:
      error('a block whose MLP has no projection needs a feature head')

    def conv2d(ic, oc, k):
      if quantize:
        return QConv2d(ic, oc, k, padding='same', bits=quantize)
      else:
        return nn.Conv2d(ic, oc, k, padding='same')

    # The quantizer of the block output: the shared one if given, a new one otherwise
    out_quantizer = as_quantizer(out_quantizer)
    if out_quantizer is None:
      out_quantizer = new_act_quantizer(quantize)

    # The quantizers of the block input and output are kept as plain references, not registered again:
    # they already belong to another block or to a layer below. The input one is used only when
    # exporting the model; the output one is that of the last layer before the feature head.
    object.__setattr__(self, 'in_quantizer',  as_quantizer(in_quantizer))
    object.__setattr__(self, 'out_quantizer', out_quantizer)

    self.spat_conv  = conv2d(in_channels, out_channels, 3)
    self.spat_norm  = get_norm(norm, out_channels)
    self.spat_quant = new_act_quantizer(quantize) if has_expd else out_quantizer

    self.expd_conv = self.expd_quant = None
    if has_expd:
      self.expd_conv  = conv2d(out_channels, hidden_channels, 1)
      self.expd_quant = new_act_quantizer(quantize) if has_proj else out_quantizer

    self.proj_conv = self.proj_quant = None
    if has_proj:
      self.proj_conv  = conv2d(hidden_channels, out_channels, 1)
      self.proj_quant = out_quantizer

    self.fe_conv = self.fe_quant = None
    if fe_channels is not None:
      # The feature head reads the last layer: the hidden one if the MLP has no projection
      fe_in_channels = hidden_channels if has_expd and not has_proj else out_channels
      self.fe_conv  = conv2d(fe_in_channels, fe_channels * 4, 1)
      self.fe_quant = fe_quantizer

  def forward(self, x):
    x = out = fake_quantize(F.relu(self.spat_norm(self.spat_conv(x))), self.spat_quant)
    if self.expd_conv is not None:
      out = fake_quantize(F.relu(self.expd_conv(out)), self.expd_quant)
      if self.proj_conv is not None:
        out = fake_quantize(F.relu(self.proj_conv(out) + x), self.proj_quant)
    if self.fe_conv is None:
      return out
    fe = F.pixel_shuffle(fake_quantize(self.fe_conv(out), self.fe_quant), 2)
    if self.expd_conv is not None and self.proj_conv is None:
      return fe # the feature head is the projection: the block has no output
    return out, fe

# Pads the bottom and the right of an image tensor to the specified size: with zeros, or in
# 'replicate' mode with the nearest pixels of the image
def pad_to_size(x, size, mode='constant'):
  padding = (0, size[1] - x.shape[-1], 0, size[0] - x.shape[-2])
  return F.pad(x, padding, mode=mode) if any(padding) else x

def max_pool2d(x):
  return F.max_pool2d(x, 2, 2)

def avg_pool2d(x):
  return F.avg_pool2d(x, 2, 2)

def nearest_upsample(x):
  return F.interpolate(x, scale_factor=2, mode='nearest')

def linear_upsample(x):
  return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)

# The nearest upsampling of an input added to a skip of the same channels. The inputs and their sum
# share one quantizer, that of the skip (unsigned: both are outputs of ReLU), so the quantized sum is
# the saturated sum of the quantized inputs. up_quantizer and skip_quantizer are plain references used
# only when exporting the model.
class UpsampleAdd(nn.Module):
  def __init__(self, up_quantizer, skip_quantizer):
    super().__init__()
    object.__setattr__(self, 'up_quantizer',   as_quantizer(up_quantizer))
    object.__setattr__(self, 'skip_quantizer', as_quantizer(skip_quantizer))
    if self.up_quantizer is not self.skip_quantizer:
      error('the inputs of an additive skip must share a quantizer')
    self.out_quantizer = self.skip_quantizer

  def forward(self, x, skip):
    return fake_quantize(nearest_upsample(x) + skip, self.out_quantizer)

## -----------------------------------------------------------------------------
## U-Net model
## -----------------------------------------------------------------------------

class UNetFE(nn.Module):
  def __init__(self, in_channels, out_channels, norm='layer', quantize=8, inference_only=False):
    super(UNetFE, self).__init__()

    self.in_channels  = in_channels
    self.out_channels = out_channels

    # Number of channels per layer. The coarsest levels are wider: they cost little.
    ic = in_channels
    oc0, oc1, oc2, oc3, oc4 = out_channels
    expansion = 2 # of the MLPs (the hidden layer has this many times the channels of the block)

    mca  = 64    # embedding MLP hidden
    mcb  = 32    # embedding MLP output
    mc   = mcb*4 # embedding output (pixel-unshuffled)
    ec0  = 96
    ec1  = 96
    ec2  = 128
    ec3  = 128
    ec4a = 192
    ec4b = ec2   # bottleneck output: added to skip3, so it has its channels
    dc3  = ec1   # added to skip2
    dc2  = ec0   # added to skip1
    dc1  = mc    # added to skip0
    dc0  = 128

    # Quantize the extracted features to 8-bit E3M4 floating-point numbers, to save memory bandwidth
    # The softmax logits of a pixel may all be far from zero, as only their differences matter: with
    # an exponent bias of 2, the range of [-62, 62] keeps them from clipping, with a step of 1/32
    # below 1, which doubles with every doubling of the magnitude
    # Created in inference mode only: these are the network's output logits, so there is nothing
    # downstream that could learn to compensate for the rounding
    if quantize and inference_only:
      fe_quantizer = FloatQuant(exp_bits=3, mant_bits=4, exp_bias=2)
    else:
      fe_quantizer = None

    # Embedding of the input, pixel-unshuffled to the resolution of level 0
    self.embed = EmbedConvBlock(ic, mca, mcb, norm=norm, quantize=quantize)

    block = partial(ConvBlock, expansion=expansion, norm=norm, quantize=quantize, fe_quantizer=fe_quantizer)

    # Encoder: the output of a level is max pooled
    self.enc0 = block(mc,  ec0, in_quantizer=self.embed)
    self.enc1 = block(ec0, ec1, in_quantizer=self.enc0)
    self.enc2 = block(ec1, ec2, in_quantizer=self.enc1)
    self.enc3 = block(ec2, ec3, in_quantizer=self.enc2)

    # Bottleneck: two spatial convolutions without MLPs
    self.enc4a = block(ec3,  ec4a, expansion=None, in_quantizer=self.enc3)
    self.enc4b = block(ec4a, ec4b, expansion=None, in_quantizer=self.enc4a, out_quantizer=self.enc2,
                       fe_channels=oc4)

    # Decoder: a level adds the nearest upsampling of the output of the level below to the skip
    # (dec_addX); its spatial convolution reads the sum and is the learned upsampling filter. The output of
    # the level below shares the quantizer of the skip, and so does the sum: the runtime adds the quantized
    # inputs with saturation. At the finest level the feature head is the projection of the MLP.
    self.dec_add3 = UpsampleAdd(self.enc4b, self.enc2)
    self.dec3     = block(ec2, dc3, in_quantizer=self.dec_add3, out_quantizer=self.enc1, fe_channels=oc3)

    self.dec_add2 = UpsampleAdd(self.dec3, self.enc1)
    self.dec2     = block(ec1, dc2, in_quantizer=self.dec_add2, out_quantizer=self.enc0, fe_channels=oc2)

    self.dec_add1 = UpsampleAdd(self.dec2, self.enc0)
    self.dec1     = block(ec0, dc1, in_quantizer=self.dec_add1, out_quantizer=self.embed, fe_channels=oc1)

    self.dec_add0 = UpsampleAdd(self.dec1, self.embed)
    self.dec0     = block(mc,  dc0, in_quantizer=self.dec_add0, project=False, fe_channels=oc0)

    # Images must be padded to multiples of the alignment
    self.alignment = 16 * 2

  def forward(self, input):
    # Embedding
    x = skip0 = self.embed(input)

    # Encoder
    x = skip1 = max_pool2d(self.enc0(x))
    x = skip2 = max_pool2d(self.enc1(x))
    x = skip3 = max_pool2d(self.enc2(x))
    x = max_pool2d(self.enc3(x))

    # Bottleneck
    x = self.enc4a(x)
    x, out4 = self.enc4b(x)

    # Decoder
    x, out3 = self.dec3(self.dec_add3(x, skip3))
    x, out2 = self.dec2(self.dec_add2(x, skip2))
    x, out1 = self.dec1(self.dec_add1(x, skip1))
    out0    = self.dec0(self.dec_add0(x, skip0))

    return [out0, out1, out2, out3, out4]

## -----------------------------------------------------------------------------
## Kernel-predicting U-Net model
## -----------------------------------------------------------------------------

# Builds a {name: channel-slice} dict from an ordered [(name, num_channels), ...] list, so predicted
# feature channels are addressed by name (self.fch['resample']) instead of hand-computed indices.
def _feature_slices(name_ch_list):
  fch, ch_sum = {}, 0
  for name, ch in name_ch_list:
    fch[name] = slice(ch_sum, ch_sum + ch)
    ch_sum += ch
  return fch

def _feature_channels(name_ch_list):
  return sum(ch for _, ch in name_ch_list)

class KPUNet(nn.Module):
  def __init__(self, aovs, transfer_fn, num_timesteps=1, quantize=8, inference_only=False):
    super(KPUNet, self).__init__()

    self.transfer_fn = transfer_fn
    self.temporal = num_timesteps > 1
    self.inference_only = inference_only

    # The history weights are scaled to cap them at 1 - 1/N, the weight that a running average over
    # N = max_accum_frames frames gives its history in the last frame. The color history is an
    # exponential moving average, so a history weight of w decays over about 1/(1-w) frames, which the
    # cap limits to N. A running average needs no higher weight within a training sequence of N
    # frames, and what the model does with older history is never trained: without the cap it is free
    # to accumulate far longer at inference than training ever exercised, and the per-frame
    # reprojection error then integrates over that whole window. N is the length of the training
    # sequences, so the cap is the highest weight that training exercises. It limits the weight, not
    # the age of what the history holds: older frames keep a decaying share. For the hidden state it
    # limits only the blend, as the network computes the new state from the previous one as well.
    # Scaling rather than clamping keeps a gradient everywhere instead of saturating against a flat
    # ceiling. A weight of 0 stays 0, which both recurrences need in order to drop their history
    # entirely on a disocclusion.
    max_accum_frames = num_timesteps
    self.accum_scale = 1. - 1. / max_accum_frames if self.temporal else 1.

    if self.temporal:
      self.filter_kernel_size   = K = 3
      self.resample_kernel_size = L = 3
    else:
      self.filter_kernel_size = K = 5

    self.main_aov = get_main_aov(aovs)
    if self.temporal and 'z' not in aovs:
      raise RuntimeError('temporal model requires depth AOV')
    if self.temporal and 'mvzb' not in aovs:
      raise RuntimeError('temporal model requires motion vector AOV with depth change (mvzb)')
    AUX_AOV_LIST = ['alb', 'dalb', 'salb', 'nrm', 'rgh']
    self.aux_aov_list = [aov for aov in AUX_AOV_LIST if aov in (aovs - {self.main_aov})]
    # The network does not get the depth as it is, but its slope
    self.has_depth = 'z' in (aovs - {self.main_aov})

    main_channels = len(get_model_aov_channels(self.main_aov))
    aux_channels  = len(get_model_aov_channels(self.aux_aov_list))

    in_channels  = main_channels + aux_channels
    out_channels = main_channels
    if self.has_depth:
      in_channels += 1 # depth slope

    # Predicted feature channels per pyramid level
    fch_list_coarsest = [('filter', K*K)]
    fch_list_middle   = fch_list_coarsest + [('upsample', 4), ('blend', 1)]
    fch_list_finest   = fch_list_middle

    if self.temporal:
      self.hidden_channels = 4

      in_channels += main_channels # warped previous output
      in_channels += self.hidden_channels
      in_channels += 1 # disocclusion
      in_channels += 2 # resample coords
      in_channels += 2 # motion speeds

      # The features of the finest level are ordered for the runtime, which stores them in two tensors
      # of 16 one-byte features per pixel: the output filter reads the first 20 features, the first
      # tensor and the first dword of the second, and the input pyramid the second tensor. The history
      # gate, which both need, is the 20th feature, the last that the output filter reads.
      fch_list_finest = fch_list_middle + [('hidden', self.hidden_channels),
                                           ('hidden_blend', 1),                  # output filter
                                           ('hist_gate', 1),                     # both
                                           ('resample', L*L), ('hist_blend', 1)] # input pyramid

    self.fch = _feature_slices(fch_list_finest)
    fch_num_finest   = _feature_channels(fch_list_finest)
    fch_num_middle   = _feature_channels(fch_list_middle)
    fch_num_coarsest = _feature_channels(fch_list_coarsest)
    fe_channels = [fch_num_finest, fch_num_middle, fch_num_middle, fch_num_middle, fch_num_coarsest]

    # Batch norm folds exactly into the exported convolutions, so the spatial model can keep it on
    # for the whole training instead of fading a norm out. The temporal model runs the feature
    # extractor once per time step on a recurrent state, which would make the batch statistics
    # depend on the position in the sequence, so it keeps layer norm with the decay schedule.
    norm = 'layer' if self.temporal else 'batch'

    self.feature_extract = UNetFE(in_channels, fe_channels, norm=norm, quantize=quantize,
                                  inference_only=inference_only)

    self.in_channels  = in_channels
    self.out_channels = out_channels
    self.alignment = self.feature_extract.alignment


  # True if the model normalizes with the decayed layer norm, False if it uses batch norm
  def has_norm_decay(self):
    return any(isinstance(module, DecayedLayerNorm) for module in self.modules())

  # No-op for a model using batch norm, which is kept enabled and folded away at export instead
  def set_norm_weight(self, weight):
    with torch.no_grad():
      for module in self.modules():
        if isinstance(module, DecayedLayerNorm):
          module.norm_weight.fill_(weight)

  # Returns the size to pad an image of the specified size to for inference: a multiple of the
  # alignment, with a width of at least 2 pixels at the coarsest level (2 * alignment), as the
  # runtime requires
  def get_padded_size(self, size):
    H, W = size
    return (round_up(H, self.alignment), max(round_up(W, self.alignment), 2 * self.alignment))

  # Returns the history of the first frame of a sequence, which has no previous frame: it stands in for a
  # history that does not exist yet (exists is 0, and 1 in the history that the model returns) and is all
  # zeros, like the history of the runtime after a reset. Its tensors are like those of the history that
  # the model returns, so all frames run the same compiled code: it must be created in the gradient and
  # autocast modes that the model is called in.
  def get_initial_history(self, input, output_size=None):
    N, _, H, W = input['z'].shape
    OH, OW = (H, W) if output_size is None else output_size
    device = input['z'].device

    # The output and the hidden state have gradients whenever they are computed, and the hidden state
    # has the precision of the network
    requires_grad = torch.is_grad_enabled()
    hidden_dtype  = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) \
                    else torch.float32

    return {'output': torch.zeros(N, self.out_channels, OH, OW, device=device,
                                  requires_grad=requires_grad),
            'dilated_depth': torch.zeros(N, 1, H, W, device=device),
            'hidden': torch.zeros(N, self.hidden_channels, OH, OW, dtype=hidden_dtype, device=device,
                                  requires_grad=requires_grad),
            'jitter_offset': torch.zeros(input['jitter_offset'].shape, device=device),
            'exists': torch.zeros((), device=device)}

  # The network processes the images padded with zeros to padded_output_size, if specified. The
  # output has the size of the output image (output_size, by default that of the input), and so does
  # the history, except its dilated depth, which has the size of the input. A temporal model needs the
  # history of the previous frame, which is the initial history for the first frame.
  def forward(self, input, history=None, input_size=None, output_size=None, padded_output_size=None,
              exposure=None, i=0, t=0):
    K = self.filter_kernel_size
    if self.temporal:
      L = self.resample_kernel_size

    input_main = input[self.main_aov]

    input_main_exp = input_main if exposure is None else input_main * exposure
    fe_input_list = [self.transfer_fn(input_main_exp)]
    for aov in self.aux_aov_list:
      fe_input_list.append(input[aov])
    fe_input = torch.cat(fe_input_list, dim=1)

    if self.temporal:
      motion_xyz  = input['mvzb']      # 2.5D motion vector
      motion      = motion_xyz[:, :2]  # 2D motion vector
      depth_delta = motion_xyz[:, 2:3] # linear depth delta

      # Without an existing history there is nothing to warp, so the motion is ignored
      motion = motion * history['exists']

      jitter_offset = input['jitter_offset']
      depth = input['z'].float()
      dilated_motion, dilated_depth = dilate(motion, depth, mode='min', input_size=input_size)
      depth_slope = get_depth_slope(depth, dilated_depth)

      # Nothing of the history of the first frame is valid, also where the depth is zero like its own
      disocclusion = get_disocclusion_mask(depth, depth_delta,
                                           history['dilated_depth'],
                                           dilated_motion,
                                           jitter_offset, history['jitter_offset'],
                                           input_size=input_size) * history['exists']

      fe_input = torch.cat((fe_input, disocclusion, depth_slope), dim=1)
      fe_input, resample_coord = nearest_resample_unjitter2d(fe_input, jitter_offset,
                                                              input_size, output_size)

      dilated_motion, _ = nearest_resample_unjitter2d(dilated_motion, jitter_offset,
                                                      input_size, output_size,
                                                      scale_xy=True)

      motion, _ = nearest_resample_unjitter2d(motion, jitter_offset,
                                              input_size, output_size,
                                              scale_xy=True)

      motion_speed  = torch.linalg.norm(motion, dim=1, keepdim=True)
      motion_speed1 = torch.clamp(motion_speed, max=1.)
      motion_speed2 = torch.clamp(motion_speed / 64., max=1.)

      fe_input = torch.cat((fe_input, resample_coord, motion_speed1, motion_speed2), dim=1)

      #save_image('train_%d_%d_inputhr.png' % (i, t), input[0][0:3])
      #save_image('train_%d_%d_motionhr.png' % (i, t), motion[0][0:2])

      prev_output_main = warp(history['output'], dilated_motion, mode='catmull_rom_clamp',
                              padding_mode='zeros')
      prev_hidden = warp(history['hidden'], dilated_motion, mode='catmull_rom_clamp',
                         padding_mode='zeros')

      prev_output_main_exp = prev_output_main if exposure is None else prev_output_main * exposure
      fe_input = torch.cat((fe_input, self.transfer_fn(prev_output_main_exp), prev_hidden), dim=1)
    elif self.has_depth:
      # The spatial model gets the slope of the depth as well
      depth = input['z'].float()
      depth_slope = get_depth_slope(depth, dilate(depth, mode='min', input_size=input_size))
      fe_input = torch.cat((fe_input, depth_slope), dim=1)

    # The network processes the image at its padded size: the pixels outside the image have zero input
    image_size = fe_input.shape[-2:]
    if padded_output_size is None:
      padded_output_size = image_size # not padded
    f = self.feature_extract(pad_to_size(fe_input, padded_output_size))

    if self.temporal:
      f0_unpad = f[0][..., :image_size[0], :image_size[1]] # without the padding
      input_main = kernel_resample_unjitter2d(input_main, f0_unpad[:, self.fch['resample']], L,
                                              jitter_offset, input_size, output_size)
      history_gate_logit = f0_unpad[:, self.fch['hist_gate']]
      history_gate       = torch.sigmoid(history_gate_logit)
      history_weight     = torch.sigmoid(f0_unpad[:, self.fch['hist_blend']]) * history_gate \
                           * self.accum_scale * history['exists']
      input_main = blend(input_main, prev_output_main, history_weight)

    # The pyramid is built from the padded image: the padding repeats the nearest pixels of the image
    main0 = pad_to_size(input_main, padded_output_size, mode='replicate')
    main1 = avg_pool2d(main0)
    main2 = avg_pool2d(main1)
    main3 = avg_pool2d(main2)
    main4 = avg_pool2d(main3)

    main4 = kernel_filter2d(main4, f[4][:, self.fch['filter']], K)
    main3 = kernel_filter2d(main3, f[3][:, self.fch['filter']], K)
    main2 = kernel_filter2d(main2, f[2][:, self.fch['filter']], K)
    main1 = kernel_filter2d(main1, f[1][:, self.fch['filter']], K)
    main0 = kernel_filter2d(main0, f[0][:, self.fch['filter']], K)

    main3 = blend(main3, kernel_upsample2d(main4, f[3][:, self.fch['upsample']]),
                  torch.sigmoid(f[3][:, self.fch['blend']]))
    main2 = blend(main2, kernel_upsample2d(main3, f[2][:, self.fch['upsample']]),
                  torch.sigmoid(f[2][:, self.fch['blend']]))
    main1 = blend(main1, kernel_upsample2d(main2, f[1][:, self.fch['upsample']]),
                  torch.sigmoid(f[1][:, self.fch['blend']]))
    main0 = blend(main0, kernel_upsample2d(main1, f[0][:, self.fch['upsample']]),
                  torch.sigmoid(f[0][:, self.fch['blend']]))
    main0 = main0[..., :image_size[0], :image_size[1]]

    if self.temporal:
      # Share rejection with color history; hidden_blend still controls retention independently.
      hidden_new = torch.sigmoid(f0_unpad[:, self.fch['hidden']])
      hidden_weight = torch.sigmoid(f0_unpad[:, self.fch['hidden_blend']]) * history_gate \
                      * self.accum_scale * history['exists']
      # The hidden state keeps the precision of the network, which the initial history must have too
      assert prev_hidden.dtype == hidden_new.dtype
      hidden = blend(hidden_new, prev_hidden, hidden_weight)

      output  = {self.main_aov: main0,
                 'dilated_motion': dilated_motion}
      if not self.inference_only:
        # Keep logits available for the history gate loss in both training and validation.
        output['history_gate_logit'] = history_gate_logit

      # The history owns its tensors, which are contiguous like those of the initial history
      history = {'output': main0.contiguous(),
                 'dilated_depth': dilated_depth,
                 'hidden': hidden,
                 'jitter_offset': jitter_offset.clone(memory_format=torch.contiguous_format),
                 'exists': torch.ones_like(history['exists'])}

      return output, history
    else:
      return {self.main_aov: main0}
