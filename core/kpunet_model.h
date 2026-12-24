// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common/platform.h"

OIDN_NAMESPACE_BEGIN

  // -----------------------------------------------------------------------------------------------
  // KPU-Net predicted-feature layout -- SINGLE SOURCE OF TRUTH for the fe_conv channel indices.
  //
  // The finest decoder block (dec0.fe_conv) predicts a stack of per-pixel feature channels
  // that drive the post-processing (kernel-predicting filter, learned 2x2 pyramid upsampling, blend,
  // and -- for a recurrent model -- the hidden state and learned input resampling). The producer (the
  // store of the feature convolution) and the consumers (InputPyramid, OutputFilter L0) must agree on
  // the exact channel indices/counts, so every such constant is derived here. Nothing in the
  // operation/kernel code hardcodes a channel number.
  //
  // The layout is determined by exactly two things, and this struct takes both as parameters:
  //   temporal -- whether the model is recurrent; adds the hidden state and all of group B
  //   K        -- the KxK kernel-prediction filter
  // The size is never inferred from the kind: a spatial model may be 3x3 or 5x5. The one restriction
  // is the reverse -- the RECURRENT model is only trained at 3x3 -- which is asserted below and lets
  // group B and the split layout stay a fixed size.
  //
  // A recurrent finest head is stored SPLIT by consumer into two compact HWC tensors, to keep each
  // consumer's DRAM read to a single 16-byte message per pixel. The model emits GROUP A first, then
  // GROUP B, so the feature head store splits them at A into two contiguous per-consumer tensors --
  // no per-subgroup remap:
  //   group A (OutputFilter L0): [filter, upsample, blend]                                    (14 ch)
  //   group B (InputPyramid):    [hidden, hidden blend, history gate, resample, history blend] (16 ch)
  // A non-recurrent head has no group B and is stored as a single unsplit tensor.
  //
  // Only the finest level carries the recurrence; the coarser levels emit middleC (or coarsestC,
  // which predicts no upsample or blend) channels regardless of temporal.
  // -----------------------------------------------------------------------------------------------
  template<bool temporal, int K>
  struct KPUNetFeatures
  {
    static_assert(K == 3 || K == 5, "unsupported kernel-prediction filter size");
    static_assert(!temporal || K == 3,
                  "the recurrent model supports only a 3x3 kernel-prediction filter");

    static constexpr int resampleK = 3; // L in the algebra below -- an LxL learned input resample

    // --- group A: consumed by the OutputFilter (finest level; same layout as middle levels) ----
    static constexpr int kernelC      = K * K; // K*K kernel-prediction softmax weights
    static constexpr int upsampleC    = 4;     // 2x2 learned pyramid upsampling softmax weights
    static constexpr int blendC       = 1;     // coarse/fine blend weight
    static constexpr int kernelBase   = 0;
    static constexpr int upsampleBase = kernelBase + kernelC;
    static constexpr int blendBase    = upsampleBase + upsampleC;
    static constexpr int A            = kernelC + upsampleC + blendC;

    // --- group B: consumed by the InputPyramid (recurrent only; empty otherwise) ---------------
    static constexpr int hiddenC         = temporal ? 4 : 0; // recurrent hidden state
    static constexpr int hiddenBlendC    = temporal ? 1 : 0; // hidden state blend weight
    static constexpr int histGateC       = temporal ? 1 : 0; // shared history rejection gate
    static constexpr int resampleC       = temporal ? resampleK * resampleK : 0; // L*L input resample
    static constexpr int histWeightC     = temporal ? 1 : 0; // color history blend weight
    static constexpr int hiddenBase      = 0;
    static constexpr int hiddenBlendBase = hiddenBase + hiddenC;
    static constexpr int histGateBase    = hiddenBlendBase + hiddenBlendC;
    static constexpr int resampleBase    = histGateBase + histGateC;
    static constexpr int histWeightBase  = resampleBase + resampleC;
    static constexpr int B               = hiddenC + hiddenBlendC + histGateC + resampleC + histWeightC;

    // The finest head (stored split into the two per-consumer tensors when there is a group B)
    static constexpr int C = A + B;

    // The coarser levels: the filter taps, plus upsample and blend on all but the coarsest
    static constexpr int middleC   = kernelC + upsampleC + blendC;
    static constexpr int coarsestC = kernelC;
  };


  // -----------------------------------------------------------------------------------------------
  // KPU-Net fe_input layout -- SINGLE SOURCE OF TRUTH for the input channels of the embedding.
  //
  // The RECURRENT model requires every AOV, so its layout is fixed: the AOVs in the order below,
  // followed by the channels the InputEmbed and Disocclusion ops derive per frame. The filter sizes
  // the input tensor from C and the InputEmbed kernel writes at these offsets, so the two
  // cannot drift.
  //
  // A non-recurrent model takes colour/albedo/normal, all optional. Its AOVs sit at the same offsets
  // minus the auxiliary ones it does not carry, and the filter sizes the tensor by summing the counts
  // for the images actually set.
  // -----------------------------------------------------------------------------------------------
  template<bool temporal>
  struct KPUNetInput
  {
    // Per-AOV channel counts (the same in every model)
    static constexpr int colorC     = 3;
    static constexpr int albedoC    = 3; // diffuse albedo in the recurrent model
    static constexpr int specularC  = 3;
    static constexpr int normalC    = 3;
    static constexpr int roughnessC = 1;

    // Which AOVs this model takes. Only the recurrent one uses the auxiliary set, which is why the
    // offsets below differ between the two: without the specular albedo, the normal moves to 6.
    static constexpr bool hasSpecular  = temporal;
    static constexpr bool hasRoughness = temporal;

    // Derived per frame by the InputEmbed / Disocclusion ops (recurrent model only)
    static constexpr int disocclusionC  = temporal ? 1 : 0;
    static constexpr int depthSlopeC    = temporal ? 1 : 0; // (depth - dilatedDepth) / depth
    static constexpr int resampleCoordC = temporal ? 2 : 0; // fractional (x, y)
    static constexpr int motionSpeedC   = temporal ? 2 : 0; // clamp(|mv|), clamp(|mv|/64)
    static constexpr int prevOutputC    = temporal ? 3 : 0; // warped, transfer-encoded
    static constexpr int prevHiddenC    = temporal ? 4 : 0; // warped, dequantized

    // fe_input offsets                                                    recurrent / spatial
    static constexpr int colorBase         = 0;
    static constexpr int albedoBase        = colorBase     + colorC;                                //  3 /  3
    static constexpr int specularBase      = albedoBase    + albedoC;                               //  6 /  -
    static constexpr int normalBase        = specularBase  + (hasSpecular  ? specularC  : 0);       //  9 /  6
    static constexpr int roughnessBase     = normalBase    + normalC;                               // 12 /  -
    static constexpr int disocclusionBase  = roughnessBase + (hasRoughness ? roughnessC : 0);       // 13 /  -
    static constexpr int depthSlopeBase    = disocclusionBase  + disocclusionC;                     // 14 /  -
    static constexpr int resampleCoordBase = depthSlopeBase    + depthSlopeC;                       // 15 /  -
    static constexpr int motionSpeedBase   = resampleCoordBase + resampleCoordC;                    // 17 /  -
    static constexpr int prevOutputBase    = motionSpeedBase   + motionSpeedC;                      // 19 /  -
    static constexpr int prevHiddenBase    = prevOutputBase    + prevOutputC;                       // 22 /  -
    static constexpr int C                 = prevHiddenBase    + prevHiddenC;                       // 26 /  9
  };


  // -----------------------------------------------------------------------------------------------
  // Reverse-Z perspective depth projection coefficients for converting hardware depth to linear depth
  // in the disocclusion op (the far plane may be infinite):
  //   hwDepth = (depth * m22 + m32) / depth  =>  depth = m32 / (hwDepth - m22).
  // Non-inverted hardware depth is 1 - hwDepth, with the coefficients 1 - m22 and -m32.
  // -----------------------------------------------------------------------------------------------
  struct ReverseZProjection
  {
    float m22, m32;

    ReverseZProjection(float nearZ, float farZ)
    {
      if (farZ == std::numeric_limits<float>::infinity())
      {
        m22 = 0.f;
        m32 = nearZ;
      }
      else
      {
        m22 = nearZ / (nearZ - farZ);
        m32 = nearZ * farZ / (farZ - nearZ);
      }
    }
  };


  // Widest predicted-feature head across the models, in FEATURES (the raw output of fe_conv is 4x this,
  // the pixel_shuffle(2) expansion). Used by the dispatcher of the block kernel to size its instantiation
  // matrix -- the kernel itself never sees it.
  constexpr int maxKPUNetFeatureC =
    KPUNetFeatures<true, 3>::C > KPUNetFeatures<false, 5>::C
      ? KPUNetFeatures<true, 3>::C    // 30 -- recurrent 3x3
      : KPUNetFeatures<false, 5>::C;  // 30 -- non-recurrent 5x5

OIDN_NAMESPACE_END
