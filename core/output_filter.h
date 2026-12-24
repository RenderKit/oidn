// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "op.h"
#include "image.h"
#include "tensor.h"

OIDN_NAMESPACE_BEGIN

  // Fused KxK kernel-predicting filter + learned 2x2 upsample + blend step of the KPU-Net
  // multi-scale post-processing pipeline. Operates on a single pyramid level at a time, taking:
  //
  //   * fine:     C-channel color image of the pyramid level being filtered (chw FP16).
  //   * features: K*K-channel (coarsest) or (K*K + 4 + 1)-channel (middle/finest) fe_conv output --
  //               K*K filter logits (softmaxed), 4 upsample neighbor logits (softmaxed), and 1 blend
  //               weight logit (sigmoid'd).
  //   * coarse:   the already-filtered coarser level (C channels, half the dims) -- empty for the
  //               coarsest level which has no upsample/blend.
  //
  // Three variants are produced via template parameters in the SYCL kernel:
  //   * Coarsest (level 4):    filter only -> dst tensor
  //   * Middle   (levels 1..3): filter + learned upsample(coarse) + blend -> dst tensor
  //   * Finest   (level 0):    filter + learned upsample(coarse) + blend -> dst image (+ history)
  enum class OutputFilterVariant
  {
    Coarsest,  // filter only, write to tensor
    Middle,    // filter + upsample + blend, write to tensor
    Finest     // filter + upsample + blend, write to output image
  };

  struct OutputFilterDesc
  {
    OutputFilterVariant variant;
    // KxK kernel-prediction filter size. A PRIMARY model quantity -- the feature channel count
    // follows from it (K*K taps, plus upsample and blend on all but the coarsest level), not the
    // other way around, and it is not implied by the kind of filter. Deliberately has NO default.
    int filterK;
    // Feature channels the head carries besides the K*K taps: 4 learned 2x2 upsampling logits and 1
    // blend weight on every level but the coarsest.
    int upsampleC = 0;
    int blendC    = 0;
    TensorDesc fineDesc;     // fine pyramid level (C, H, W) -- the level being filtered
    TensorDesc featuresDesc; // K*K ch (coarsest) or K*K+upsampleC+blendC ch (other) features
    TensorDesc coarseDesc;   // coarser filtered level (C, H/2, W/2); ignored for coarsest
    TensorDesc dstDesc;      // dst tensor (C, H, W); ignored for finest variant
    ImageDesc  dstImageDesc; // dst image; used for finest variant only
    // Full temporal recurrence (Finest only): store the unclamped output to the output history
    // tensor (4ch HWC FP16, 8 bytes/pixel, padded to 4 channels).
    bool storeHistory = false;
    TensorDesc historyDesc; // 4ch hwc FP16 output history, output res (history write)
  };

  class OutputFilter : public BaseOp, protected OutputFilterDesc
  {
  public:
    OutputFilter(const OutputFilterDesc& desc);

    OutputFilterVariant getVariant() const { return variant; }
    TensorDesc getDstDesc() const { return dstDesc; }
    Ref<Tensor> getDst() const { return dst; }
    TensorDesc getHistoryDesc() const { return historyDesc; }

    void setFine(const Ref<Tensor>& tensor);
    void setFeatures(const Ref<Tensor>& tensor);
    void setCoarse(const Ref<Tensor>& tensor);
    void setDst(const Ref<Tensor>& tensor);
    void setDstImage(const Ref<Image>& image);
    // Full recurrence (Finest): the output history write target (4ch HWC FP16).
    void setHistory(const Ref<Tensor>& history);

  protected:
    void check();

    Ref<Tensor> fine;
    Ref<Tensor> features;
    Ref<Tensor> coarse;
    Ref<Tensor> dst;
    Ref<Image>  dstImage;
    Ref<Tensor> history;
  };

OIDN_NAMESPACE_END
