// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "op.h"
#include "image.h"
#include "tensor.h"

OIDN_NAMESPACE_BEGIN

  // Input-side image pyramid downsampler.
  //
  // Builds a 5-level avg-pool pyramid in chw FP16:
  //   pyramid[0] = color (replicated into the padding to the padded tile size)
  //   pyramid[i+1] = avg_pool2d(pyramid[i])    (i = 0..3)
  // The color is sanitized where it is read (NaN becomes 0, the rest is clamped to [0, HLF_MAX]), so
  // all levels are finite and within the half range, and everything filtered from them is finite.
  //
  // In the temporal + upscaling variant, pyramid[0] is the color resampled to the (higher) output
  // resolution and unjittered using a learned L*L kernel predicted by dec0 (group B features), then
  // blended with the warped previous output using the predicted history blend and gate weights, and
  // replicated into the padding. It also updates the recurrent hidden state in place using the same
  // shared history gate.
  struct InputPyramidDesc
  {
    TensorDesc pyramidDesc[5];
    int imageH = 0;          // logical (unpadded) output height; padding replicates the edge
    int imageW = 0;          // logical (unpadded) output width; padding replicates the edge
    bool temporal = false;   // temporal variant: learned resample+unjitter + history/hidden blend
    TensorDesc featuresDesc; // group B features of dec0 (hidden + resample + history); temporal only
  };

  class InputPyramid : public BaseOp, protected InputPyramidDesc
  {
  public:
    InputPyramid(const InputPyramidDesc& desc);

    TensorDesc getPyramidDesc(int level) const { return pyramidDesc[level]; }
    Ref<Tensor> getPyramid(int level) const { return pyramid[level]; }

    void setColor(const Ref<Image>& color);
    void setPyramid(int level, const Ref<Tensor>& tensor);
    void setFeatures(const Ref<Tensor>& features); // temporal: group B features of dec0
    // Full recurrence: the raw warped previous output (from InputEmbed), consumed by the L0
    // history blend blend(acc, warpedPrevOutput, histWeight).
    void setWarpedPrevOutput(const Ref<Tensor>& warpedPrevOutput);
    // Full recurrence: the warped previous hidden state (from InputEmbed) and the hidden history
    // write target (4ch HWC FP16, read by InputEmbed on the next frame).
    void setWarpedPrevHidden(const Ref<Tensor>& warpedPrevHidden);
    void setHistoryHidden(const Ref<Tensor>& historyHidden);
    // Scales both history blend weights (color and hidden): the model's accumulation scale, or 0 on
    // the first frame after a reset where there is no previous frame to keep.
    void setAccumScale(float scale);
    // Per-frame resample params (temporal): jitter offset in low-res pixels and the inverse scale
    // (low-res/high-res resolution ratio per axis; 1 = no upscaling).
    void setResample(float jitterX, float jitterY, float invScaleX, float invScaleY);

  protected:
    void check();

    Ref<Image>  color;
    Ref<Tensor> pyramid[5];
    Ref<Tensor> features;                    // temporal only (group B features of dec0)
    Ref<Tensor> warpedPrevOutput;            // full recurrence only (raw warped prev output)
    Ref<Tensor> warpedPrevHidden;            // full recurrence only (warped prev hidden from InputEmbed)
    Ref<Tensor> historyHidden;               // full recurrence only (updated hidden history write target)
    float jitterX = 0.f, jitterY = 0.f;      // temporal: sub-pixel jitter (low-res pixels)
    float invScaleX = 1.f, invScaleY = 1.f;  // temporal: low-res/high-res ratio (1/upscale)
    float accumScale = 1.f;                  // temporal: accumulation scale, or 0 on frame 0
  };

OIDN_NAMESPACE_END
