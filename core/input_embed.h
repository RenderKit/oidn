// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "op.h"
#include "image.h"
#include "tensor.h"
#include "color.h"
#include "tile.h"
#include <limits>

OIDN_NAMESPACE_BEGIN

  struct InputEmbedDesc
  {
    TensorDims srcDims;
    // The two fused 1x1 convolutions, conv_a (srcC -> midC) then conv_b (midC -> dstC), both oihw
    // Float16 weights with an x Float32 bias
    TensorDesc weightADesc;
    TensorDesc biasADesc;
    TensorDesc weightBDesc;
    TensorDesc biasBDesc;
    // Channel count of the main AOV, i.e. the color image being denoised (1-4). Distinct from
    // KPUNetInput::colorC, the fixed 3 the feature extractor always consumes: this is the count
    // the recurrence carries.
    int mainC = 3;
    // Recurrent hidden-state channel count (0 when non-temporal)
    int hiddenC = 0;
    std::shared_ptr<TransferFunction> transferFunc;
    bool hdr;
    bool snorm;
    bool temporal; // temporal variant: nearest resample+unjitter of low-res AOVs to output res + 26ch assembly
  };

  class InputEmbed : public BaseOp, protected InputEmbedDesc
  {
  public:
    InputEmbed(Engine* engine, const InputEmbedDesc& desc);

    TensorDesc getDstDesc() const { return dstDesc; }
    Ref<Tensor> getDst() const { return dst; }
    // Raw warped previous output (temporal recurrence): mainC ch FP16 chw at output res, consumed by
    // the InputPyramid history blend. Empty desc for the non-temporal variant.
    TensorDesc getWarpedPrevOutputDesc() const { return warpedPrevOutputDesc; }
    // Warped previous hidden state, the op's third output: consumed by the InputPyramid, which
    // blends it with the newly predicted hidden state and stores the result to historyHidden.
    // Empty desc for the non-temporal variant.
    TensorDesc getWarpedPrevHiddenDesc() const { return warpedPrevHiddenDesc; }

    void setSrc(const Ref<Image>& color,
                const Ref<Image>& albedo,
                const Ref<Image>& specularAlbedo = nullptr,
                const Ref<Image>& normal         = nullptr,
                const Ref<Image>& roughness      = nullptr,
                const Ref<Image>& motionBack     = nullptr,
                const Ref<Image>& exposure       = nullptr);
    void setWeightA(const Ref<Tensor>& weight);
    void setBiasA(const Ref<Tensor>& bias);
    void setWeightB(const Ref<Tensor>& weight);
    void setBiasB(const Ref<Tensor>& bias);
    void setDst(const Ref<Tensor>& dst);
    void setTile(int hSrc, int wSrc, int hDst, int wDst, int H, int W);
    // Temporal recurrence inputs: dilated motion (2ch) + disocclusion (1ch) + depth slope (1ch) at
    // input res from the Disocclusion op, and the previous-frame output and hidden history tensors
    // (4ch HWC FP16 each) at output res.
    void setDilatedMotionDisoccSlope(const Ref<Tensor>& dilatedMotionDisoccSlope);
    void setHistory(const Ref<Tensor>& historyOutput, const Ref<Tensor>& historyHidden);
    void setWarpedPrevOutput(const Ref<Tensor>& warpedPrevOutput);
    void setWarpedPrevHidden(const Ref<Tensor>& warpedPrevHidden);
    // Per-frame resample params (temporal): jitter offset in low-res pixels, inverse scale
    // (low-res/high-res ratio per axis), and motion scale (0 on frame 0).
    void setResample(float jitterX, float jitterY, float invScaleX, float invScaleY,
                     float motionScaleX, float motionScaleY);

  protected:
    virtual void updateSrc() {}
    virtual void updateWeight() {}
    virtual void updateBias() {}
    void check();

    Image* getMainSrc()
    {
      return color ? color.get() : (albedo ? albedo.get() : normal.get());
    }

    TensorDesc dstDesc;
    TensorDesc warpedPrevOutputDesc; // temporal recurrence: raw warped prev output (mainC ch FP16 chw)
    TensorDesc warpedPrevHiddenDesc; // temporal recurrence: warped prev hidden (hiddenC ch FP16 hwc)
    Ref<Image> color;
    Ref<Image> albedo;
    Ref<Image> specularAlbedo; // temporal variant only
    Ref<Image> normal;
    Ref<Image> roughness;      // temporal variant only
    Ref<Image> motionBack;     // temporal variant only (raw 2.5D backward motion, for motion speed)
    Ref<Image> exposure;       // 1x1, optional: replaces the exposure of the transfer function
    Ref<Tensor> weightA;
    Ref<Tensor> biasA;
    Ref<Tensor> weightB;
    Ref<Tensor> biasB;
    Ref<Tensor> dst;
    // Temporal recurrence tensors (temporal variant only)
    Ref<Tensor> dilatedMotionDisoccSlope; // 4ch hwc [mx,my,disocc,depthSlope] Float16, input res
    Ref<Tensor> historyOutput;            // 4ch hwc FP16 previous output (padded to 4), output res
    Ref<Tensor> historyHidden;            // 4ch hwc FP16 previous hidden state, output res
    Ref<Tensor> warpedPrevOutput;         // mainC ch FP16 chw, output res (this op's second output)
    Ref<Tensor> warpedPrevHidden;         // hiddenC ch FP16 hwc, output res (this op's third output)
    Tile tile;

    // Temporal per-frame resample params
    float jitterX = 0.f, jitterY = 0.f;           // sub-pixel jitter (low-res pixels)
    float invScaleX = 1.f, invScaleY = 1.f;       // low-res/high-res ratio (1/upscale)
    float motionScaleX = 1.f, motionScaleY = 1.f; // applied to raw motion vectors on read (0 on frame 0)
  };

OIDN_NAMESPACE_END
