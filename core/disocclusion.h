// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "op.h"
#include "image.h"
#include "tensor.h"
#include <limits>

OIDN_NAMESPACE_BEGIN

  // Disocclusion mask + dilated-motion + depth-slope op (temporal filter, input resolution).
  //
  // Computes the input-resolution temporal reprojection setup:
  //   1. dilated_motion, dilated_depth = dilate(motion, guide=depth, mode='min')
  //   2. depth_slope  = (depth - dilated_depth) / max(depth, FLT_MIN)
  //   3. disocclusion = bilinear_warp(prev_dilated_depth, dilated_motion + prev_jitter - jitter)
  //                     with per-tap resolve: |min_3x3(depth + depth_delta) - d| / max(d, 1e-7) < thr
  //                     (out-of-bounds taps resolve to 0; thr = 0 on frame 0 zeroes the mask)
  //
  // Inputs (input resolution):
  //   motionBack       : mvzb 2.5D backward motion AOV (3ch: mx, my, linear depth delta)
  //   depth            : linear depth AOV (1ch, raw/undilated; non-positive/NaN/inf -> FLT_MAX), or
  //                      hardware depth (hwDepth), converted to linear depth with near/far planes
  //   dilatedDepthRead : previous frame's saved dilated linear depth (filter-owned history)
  // Outputs (input resolution):
  //   dilatedMotionDisoccSlope (4ch HWC Float16) [mx, my, disocc, depthSlope], consumed by the
  //                                              temporal InputEmbed in one gather
  //   dilatedDepthWrite        (1ch, filter-owned) current frame's dilated depth for next frame
  struct DisocclusionDesc
  {
    TensorDesc dilatedMotionDisoccSlopeDesc; // {4, H, W} hwc Float16 [mx, my, disocc, depthSlope]
    TensorDesc dilatedDepthDesc;             // {1, H, W} chw Float32 (shared by read + write buffers)
    bool hwDepth = false;                    // the depth is hardware depth instead of linear depth
  };

  class Disocclusion : public BaseOp, protected DisocclusionDesc
  {
  public:
    Disocclusion(const DisocclusionDesc& desc);

    TensorDesc getDilatedMotionDisoccSlopeDesc() const { return dilatedMotionDisoccSlopeDesc; }
    TensorDesc getDilatedDepthDesc() const { return dilatedDepthDesc; }

    void setSrc(const Ref<Image>& motionBack, const Ref<Image>& depth);
    void setDilatedMotionDisoccSlope(const Ref<Tensor>& dilatedMotionDisoccSlope);
    // Ping-pong dilated-depth history: dilatedDepthRead holds the previous frame's dilated depth
    // (bilinearly warped here), dilatedDepthWrite receives this frame's dilated depth. Swapped by
    // the filter every frame; must be two distinct buffers.
    void setDilatedDepth(const Ref<Tensor>& dilatedDepthRead, const Ref<Tensor>& dilatedDepthWrite);
    // Per-frame params: current + previous frame jitter (low-res pixels), near/far clip planes and
    // depth direction (used only with hardware depth), motion scale (0 on frame 0), and depth
    // separation threshold (0 on frame 0 to force the disocclusion mask to 0).
    void setParams(float jitterX, float jitterY,
                   float prevJitterX, float prevJitterY,
                   float nearZ, float farZ, bool invertedDepth,
                   float motionScaleX, float motionScaleY,
                   float disoccThreshold);

  protected:
    void check();

    Ref<Image>  motionBack;
    Ref<Image>  depth;
    Ref<Tensor> dilatedMotionDisoccSlope;
    Ref<Tensor> dilatedDepthRead;
    Ref<Tensor> dilatedDepthWrite;

    float jitterX = 0.f, jitterY = 0.f;
    float prevJitterX = 0.f, prevJitterY = 0.f;
    float nearZ = 0.f;
    float farZ  = std::numeric_limits<float>::infinity();
    bool  invertedDepth = false; // the hardware depth is inverted (reverse-Z)
    float motionScaleX = 1.f, motionScaleY = 1.f; // applied to the motion vectors on read
    float disoccThreshold = 0.0125f;              // relative depth difference threshold (0 on frame 0)
  };

OIDN_NAMESPACE_END
