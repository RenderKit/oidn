## Copyright 2024 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import math
import torch as torch
import torch.nn as nn
import torch.nn.functional as F

# Round using the straight-through estimator (STE) for the gradient
def round_ste(x):
  y = x.round()
  y_grad = x
  return y_grad - y_grad.detach() + y.detach()

# Scale only the gradient, without affecting the forward pass
def scale_grad(x, scale):
  y = x
  y_grad = x * scale
  return y_grad - y_grad.detach() + y.detach()


# Base class for fake quantizers
class FakeQuant(nn.Module):
  def __init__(
      self,
      bits,
      is_symmetric # signed symmetric or unsigned
  ):
    super().__init__()

    self.bits = bits
    self.is_symmetric = is_symmetric

    if is_symmetric:
      self.quant_min = -2**(bits - 1)
      self.quant_max =  2**(bits - 1) - 1
    else:
      self.quant_min = 0
      self.quant_max = 2**bits - 1

  # Return the step size to use in the forward pass (subclasses may transform it)
  def forward_step_size(self, x):
    return self.step_size

  # Reciprocal of a step size. Quantizing multiplies by this instead of dividing by the step size,
  # which is what the inference runtime does as well; dividing would round some values to a different
  # code than inference produces.
  def get_inv_step_size(self, step_size):
    return 1. / step_size

  def forward(self, x):
    step_size = self.forward_step_size(x)

    # Quantize
    xq = torch.clamp(round_ste(x.float() * self.get_inv_step_size(step_size)),
                     self.quant_min, self.quant_max)

    # Dequantize
    return (xq * step_size).to(x.dtype)

  def get_step_size(self):
    return self.step_size.reshape(-1)

  def quantize(self, x):
    xq = torch.clamp(torch.round(x.float() * self.get_inv_step_size(self.step_size)),
                     self.quant_min, self.quant_max)
    # Quantized values are returned in the smallest standard integer container that fits them.
    # 4-bit values still use an int8/uint8 container here; the TZA writer packs them into nibbles.
    dtype = {(8, False): torch.uint8,
             (8, True):  torch.int8,
             (4, False): torch.uint8,
             (4, True):  torch.int8}.get((self.bits, self.is_symmetric))
    if dtype is None:
      raise ValueError('unsupported quantization config for export: bits=%d, is_symmetric=%s'
                       % (self.bits, self.is_symmetric))
    return xq.to(dtype)


# Quantizer to small floating-point numbers: a sign bit, exp_bits exponent bits and mant_bits mantissa
# bits (3 and 4 for E3M4, an 8-bit code), with the magnitudes
#   (1 + mant / 2^mant_bits) * 2^(exp - exp_bias)  for exp > 0
#       (mant / 2^mant_bits) * 2^(1   - exp_bias)  for exp = 0 (the subnormals)
# The step doubles with every doubling of the magnitude, so a wide range does not cost precision near
# zero. No codes are reserved for infinities or NaNs: the largest exponent is an ordinary binade, and
# larger magnitudes saturate to its largest value. Not differentiable: it is meant for inference only.
class FloatQuant(nn.Module):
  def __init__(
      self,
      exp_bits,
      mant_bits,
      exp_bias
  ):
    super().__init__()

    # The codes must fit a byte, and the magnitudes in units of the smallest step a 32-bit integer
    if exp_bits < 1 or mant_bits < 1 or 1 + exp_bits + mant_bits > 8 or mant_bits + 2**exp_bits > 32:
      raise ValueError('unsupported floating-point quantization config: exp_bits=%d, mant_bits=%d'
                       % (exp_bits, mant_bits))

    self.exp_bits  = exp_bits
    self.mant_bits = mant_bits
    self.exp_bias  = exp_bias
    self.exp_max   = 2**exp_bits - 1
    self.sign_bit  = 2**(exp_bits + mant_bits)

    # Magnitudes are in units of the smallest step: integers up to the end of the first binade, and
    # multiples of a step that doubles with every binade above it
    self.magnitude_max = (2**(mant_bits + 1) - 1) << (self.exp_max - 1)

    # The smallest step, of the subnormals and the first binade, and its reciprocal: powers of two,
    # so scaling by them is exact.
    # Keep the constant step size as a Python scalar: it needs neither checkpointing nor device
    # placement, does not introduce host-to-device copies in compiled graphs, and cannot be
    # modified in place by DistributedDataParallel between temporal forward passes.
    self.step_size     = 2.**(1 - exp_bias - mant_bits)
    self.inv_step_size = 2.**(exp_bias + mant_bits - 1)

  def forward(self, x):
    return self.dequantize(self.quantize(x)).to(x.dtype)

  # The smallest step: the unit of the magnitudes
  def get_step_size(self):
    # Zero-dimensional on purpose: PyTorch treats a 0-dim CPU tensor as a scalar and accepts it in
    # ops with tensors on any device, while a one-element 1-D CPU tensor would raise a device
    # mismatch when exporting a model that lives on a GPU
    return torch.as_tensor(self.step_size, dtype=torch.float)

  # Returns the codes of the nearest values (ties to the even mantissa): the sign in the top bit, then
  # the exponent, then the mantissa
  def quantize(self, x):
    x = x.float()
    magnitude = (x * self.inv_step_size).abs().clamp(max=self.magnitude_max)

    # Number of low bits to drop: one more for every binade above the first one
    shift = torch.zeros_like(magnitude, dtype=torch.int32)
    for exp in range(2, self.exp_max + 1):
      shift += magnitude >= (2**self.mant_bits << (exp - 1))

    # Round to the remaining bits. The division is by a power of two, so it is exact and this is the
    # only rounding. Adding the result to the shifted exponent also carries a mantissa that rounds up
    # to the next binade into the exponent.
    code = (shift << self.mant_bits) + torch.round(magnitude / (1 << shift)).to(torch.int32)
    return torch.where(torch.signbit(x), code + self.sign_bit, code).to(torch.uint8)

  # Returns the values of the codes
  def dequantize(self, code):
    code = code.to(torch.int32)
    exp  = (code >> self.mant_bits) & self.exp_max
    mant = code & (2**self.mant_bits - 1)

    # Normal numbers have an implicit leading one, subnormals do not
    magnitude = torch.where(exp > 0, (2**self.mant_bits + mant) << (exp - 1).clamp(min=0), mant)
    x = magnitude * self.step_size
    return torch.where(code >= self.sign_bit, -x, x)


# Learned Step Size Quantization (Esser at al. 2019)
class LSQ(FakeQuant):
  def __init__(
      self,
      bits,
      is_symmetric,
      channel_dim=None,        # per-channel quantization if set to channel dim, per-tensor otherwise
      init=torch.tensor([1.]), # input value used to initialize the learnable step size
      eps=1e-7
  ):
    super().__init__(bits, is_symmetric)
    self.channel_dim = channel_dim

    # Initialize the learnable step size from the input statistics
    with torch.no_grad():
      if channel_dim is None:
        init_mean = init.float().abs().mean().clamp(min=eps)
      else:
        dim = [i for i in range(init.dim()) if i != channel_dim]
        init_mean = init.float().abs().mean(dim=dim, keepdim=True).clamp(min=eps)

    self.step_size = torch.nn.Parameter(2. * init_mean / math.sqrt(self.quant_max))

  def forward_step_size(self, x):
    # Apply step size gradient scale
    num_items = x.numel() # number of items to quantize
    #if self.channel_dim is not None:
    #  num_items //= x.shape[self.channel_dim]
    step_size_grad_scale = 1. / math.sqrt(num_items * self.quant_max)
    return scale_grad(self.step_size, step_size_grad_scale)


# 2D convolution with fake quantized weights
class QConv2d(nn.Conv2d):
  def __init__(self, *args, bits, **kwargs):
    super().__init__(*args, **kwargs)
    self.weight_quantizer = LSQ(bits=bits, is_symmetric=True, channel_dim=0, init=self.weight)

  def forward(self, input):
    qweight = self.weight_quantizer(self.weight)
    return F.conv2d(input, qweight, self.bias, self.stride, self.padding, self.dilation, self.groups)
