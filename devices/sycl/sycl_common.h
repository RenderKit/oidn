// Copyright 2022 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common/platform.h"
#include "core/tensor_layout.h"
#include "core/image_accessor.h"

#if defined(OIDN_ARCH_XEHPG)
#define OIDN_ARCH_XE_NAMESPACE xehpg
#elif defined(OIDN_ARCH_XE2)
#define OIDN_ARCH_XE_NAMESPACE xe2
#elif defined(OIDN_ARCH_XEHPC)
#define OIDN_ARCH_XE_NAMESPACE xehpc
#endif

#define OIDN_ARCH_XE_NAMESPACE_BEGIN namespace OIDN_ARCH_XE_NAMESPACE {
#define OIDN_ARCH_XE_NAMESPACE_END }

OIDN_NAMESPACE_BEGIN

  class SYCLEngine;

  // DPAS constants
  constexpr int dpasDepth  = 8; // DPAS depth
  constexpr int dpasRepeat = 8; // DPAS repeat count
#if defined(OIDN_ARCH_XEHPG)
  constexpr int dpasExecWidth = 8;  // output channels per DPAS sub-block
#else // Xe2 / Xe-HPC
  constexpr int dpasExecWidth = 16;
#endif

  // Data formats the DPAS path uses, keyed on the ACTIVATION data type. The data type is the
  // PRIMARY parameter: the storage types, the layouts and the accumulator all follow from it and
  // the arch, never the other way round.
  //
  // These really are DPAS properties. The weight layout names spell out the operand geometry
  // (the 8o/16o term is dpasExecWidth, the 8i is dpasDepth), and each activation layout blocks the
  // channels so that one pixel is exactly the DPAS K row of dpasDepth*4 = 32 bytes:
  //   Chw32c  32 ch x  8 bit = 32 B
  //   Chw16c  16 ch x 16 bit = 32 B
  template<DataType actType>
  struct DPASTraits;

  template<>
  struct DPASTraits<DataType::UInt8>
  {
    using ActT    = uint8_t;
    using WeightT = int8_t;
    using AccumT  = int;                        // int32 accumulator for integer operands
    static constexpr DataType     weightDataType = DataType::Int8;
    static constexpr TensorLayout actLayout      = TensorLayout::Chw32c;
  #if defined(OIDN_ARCH_XEHPG)
    static constexpr TensorLayout weightLayout   = TensorLayout::OIhw4o8i8o4i;
  #else // Xe2 / Xe-HPC
    static constexpr TensorLayout weightLayout   = TensorLayout::OIhw2o8i16o4i;
  #endif
  };

  template<>
  struct DPASTraits<DataType::Float16>
  {
    using ActT    = half;
    using WeightT = half;
    using AccumT  = float;                      // FP32 accumulator for FP16 operands
    static constexpr DataType     weightDataType = DataType::Float16;
    static constexpr TensorLayout actLayout      = TensorLayout::Chw16c;
  #if defined(OIDN_ARCH_XEHPG)
    static constexpr TensorLayout weightLayout   = TensorLayout::OIhw2o8i8o2i;
  #else // Xe2 / Xe-HPC
    static constexpr TensorLayout weightLayout   = TensorLayout::OIhw8i16o2i;
  #endif
  };

OIDN_ARCH_XE_NAMESPACE_BEGIN

  // Whether the engine supports texture images
  template<typename EngineT, typename = void>
  constexpr bool isTextureSupported = false;

#if defined(OIDN_TEXTURE)
  template<typename EngineT>
  constexpr bool isTextureSupported<EngineT, std::void_t<decltype(EngineT::textureSupported)>> =
    EngineT::textureSupported;

#if defined(OIDN_ARCH_XEHPC)
  // Textures are Windows-only, which Xe-HPC does not support, see SYCLDevice::init
  template<>
  constexpr bool isTextureSupported<SYCLEngine> = false;
#endif
#endif

  // Calls f with the storage of the images of a kernel as an std::integral_constant, instantiating
  // the texture variant only if the engine supports it
  template<typename EngineT, typename F>
  oidn_inline void dispatchImageStorage(bool texture, F&& f)
  {
    if (texture)
    {
      if constexpr (isTextureSupported<EngineT>)
        f(std::integral_constant<ImageStorage, ImageStorage::Texture>());
      else
        throw std::logic_error("texture images are not supported by the engine");
    }
    else
      f(std::integral_constant<ImageStorage, ImageStorage::Buffer>());
  }

OIDN_ARCH_XE_NAMESPACE_END

  // Clamps indices to the range [0, n-1] of a dimension of size n
  oidn_inline int clampIndex(int i, int n)
  {
    return max(min(i, n - 1), 0);
  }

  template<int N>
  oidn_inline simd<int, N> clampIndex(simd<int, N> i, int n)
  {
    return max(min(i, n - 1), 0);
  }

  // Interleaves 4 channels of N FP32 values into N contiguous FP16x4 pixels via stride-2 vector moves
  template<int N>
  oidn_inline simd<half, 4 * N> packHalf4(simd<float, N> c0, simd<float, N> c1,
                                          simd<float, N> c2, simd<float, N> c3)
  {
    simd<half, 2 * N> p01, p23;
    p01.template select<N, 2>(0) = simd<half, N>(c0);
    p01.template select<N, 2>(1) = simd<half, N>(c1);
    p23.template select<N, 2>(0) = simd<half, N>(c2);
    p23.template select<N, 2>(1) = simd<half, N>(c3);
    simd<uint32_t, 2 * N> packed;
    packed.template select<N, 2>(0) = p01.template bit_cast_view<uint32_t>();
    packed.template select<N, 2>(1) = p23.template bit_cast_view<uint32_t>();
    return packed.template bit_cast_view<half>();
  }

  // -----------------------------------------------------------------------------------------------
  // E3M4 encoding of the predicted-feature logits of the fe_conv: 8-bit floating-point codes with a
  // sign bit, then featExpBits exponent bits, then featMantBits mantissa bits, of the magnitudes
  //   (1 + mant / 2^featMantBits) * 2^(exp - featExpBias)  for exp > 0
  //       (mant / 2^featMantBits) * 2^(1   - featExpBias)  for exp = 0 (the subnormals)
  // which is the range [-62, 62] with a step of 1/32 below 1 that doubles with every binade above it.
  // No code is an infinity or a NaN. This halves the feature store/load bandwidth vs FP16.
  //
  // The exponent and the mantissa of a code are the low bits of the exponent field and the high bits of
  // the mantissa field of an FP32 number, which is the value of the code times 2^(featExpBias - 127): the
  // subnormals of the code are subnormals of FP32 too, which the kernels compute with (IEEE mode).
  constexpr int featExpBits  = 3;
  constexpr int featMantBits = 4;
  constexpr int featExpBias  = 2;
  static_assert(1 + featExpBits + featMantBits == 8, "the codes must be bytes");

  constexpr int featCodeShift = 23 - featMantBits;                       // from the code to the FP32 fields
  constexpr int featCodeMax   = (1 << (featExpBits + featMantBits)) - 1; // largest code without the sign

  // Returns 2^e, which may be subnormal
  constexpr float pow2(int e)
  {
    float v = 1.f;
    for (; e > 0; --e)
      v *= 2.f;
    for (; e < 0; ++e)
      v *= 0.5f;
    return v;
  }

  // Returns the codes of the nearest values (ties to the even code), saturated. The values are in units
  // of the smallest step, 2^(1 - featExpBias - featMantBits), which the weights have folded into the scale
  // and bias of the fe_conv.
  template<int N>
  oidn_inline simd<int8_t, N> floatToE3M4(simd<float, N> v)
  {
    // The bits of the magnitude scaled to the FP32 number of its code are, as an integer, the code with
    // featCodeShift more mantissa bits
    constexpr float codeScale = pow2(-(126 + featMantBits));
    simd<float, N> scaled = esimd::abs(v) * codeScale;
    const simd<int, N> scaledBits = scaled.template bit_cast_view<int>();
    const simd<float, N> wideCode(scaledBits);

    // Those bits are rounded off by adding a number whose floats are 2^featCodeShift apart, which leaves
    // the code in the lowest bits of the sum. Values within 2^-18 of a step from a tie may round to
    // either code: the multiplication and the conversion have rounded them to the tie first.
    constexpr float roundBase = pow2(23 + featCodeShift);
    constexpr float roundMax  = roundBase + float(featCodeMax << featCodeShift);
    simd<float, N> rounded = min(wideCode + roundBase, roundMax);

    // The code is the lowest byte of the sum, with the sign bit of the value
    const simd<uint32_t, N> sign = (simd<uint32_t, N>(v.template bit_cast_view<uint32_t>()) >> 24) & 0x80u;
    simd<uint32_t, N> code = simd<uint32_t, N>(rounded.template bit_cast_view<uint32_t>()) | sign;
    return code.template bit_cast_view<int8_t>().template select<N, 4>(0);
  }

  // Returns the values of the sign-extended codes
  template<int N>
  oidn_inline simd<float, N> e3m4ToFloat(simd<int, N> code)
  {
    // The extension of the sign leaves copies of it above the exponent, which are masked off
    constexpr uint32_t fieldMask = 0x80000000u | (uint32_t(featCodeMax) << featCodeShift);
    constexpr float valueScale = pow2(127 - featExpBias);
    simd<uint32_t, N> bits = (simd<uint32_t, N>(code) << featCodeShift) & fieldMask;
    return simd<float, N>(bits.template bit_cast_view<float>()) * valueScale;
  }

  // Channel alignment of the pixels of the HWC E3M4 logit tensors, which the feature convolution
  // stores and the input pyramid and the output filter gather: with 16 one-byte channels, a shuffled
  // output row of the convolution (2 x 8 pixels) is whole 256-byte block messages, which measured faster
  // than padding less
  constexpr int feConvDstCAlignment = 16;

OIDN_NAMESPACE_END