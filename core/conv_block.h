// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "op.h"
#include "conv.h"

OIDN_NAMESPACE_BEGIN

  // Raw output channels of the feature convolution per feature: its output is 2x2 pixel shuffled
  constexpr int feConvShuffleC = 4;

  // Descriptor of a block of the U-Net: quantized convolutions fused into one op. The source of the block
  // is that of spatConv, and each of the other convolutions reads the output of the one before it.
  //   spatConv: the spatial convolution with ReLU of the source, or of the saturated sum of the source
  //             and upSrc upsampled by 2x (nearest), which have the same channels and share the
  //             quantization scale of the sum
  //   expdConv: optional pointwise (1x1) expansion with ReLU of the output of spatConv
  //   projConv: optional pointwise projection of the expansion back to the channels of spatConv,
  //             whose output it adds, scaled by projConvResScale, before its ReLU
  //   feConv:   optional pointwise feature head of the last of these, without activation. Its output
  //             is pixel shuffled by 2x and stored as E3M4 codes, optionally split by consumer into
  //             two tensors of feConvSplitA and feConvSplitB channels. What the groups contain is the
  //             contract of the caller, not of the op.
  // The output of the block is that of its last convolution before the feature head, 2x2 max pooled
  // with pool. An expansion without the projection has no output: the block has only the features.
  // The descriptor has no default member initializers: it must be value-initialized.
  struct ConvBlockDesc
  {
    TensorDesc upSrcDesc; // undefined if there is none
    ConvDesc spatConvDesc;
    ConvDesc expdConvDesc;
    ConvDesc projConvDesc;
    float projConvResScale;
    ConvDesc feConvDesc;
    int feConvSplitA; // 0 if the features are not split
    int feConvSplitB;
    bool pool;
  };

  // Block of the U-Net
  class ConvBlock : public BaseOp, protected ConvBlockDesc
  {
  public:
    ConvBlock(const ConvBlockDesc& desc);

    bool hasUpSrc()       const { return upSrcDesc.dataType != DataType::Undefined; }
    bool hasExpdConv()    const { return bool(expdConvDesc); }
    bool hasProjConv()    const { return bool(projConvDesc); }
    bool hasFeConv()      const { return bool(feConvDesc); }
    bool hasDst()         const { return !hasExpdConv() || hasProjConv(); }
    bool hasFeConvSplit() const { return feConvSplitA > 0; }

    TensorDesc getDstDesc() const { return dstDesc; }
    Ref<Tensor> getDst() const { return dst; }

    // The features: group A (the first feConvSplitA channels) and group B (the next feConvSplitB) if
    // they are split, otherwise all of them in the first tensor
    TensorDesc getFeConvDstDesc() const { return feConvDstDesc; }
    TensorDesc getFeConvDstBDesc() const { return feConvDstBDesc; }
    Ref<Tensor> getFeConvDst() const { return feConvDst; }
    Ref<Tensor> getFeConvDstB() const { return feConvDstB; }

    void setSrc(const Ref<Tensor>& src);
    void setUpSrc(const Ref<Tensor>& upSrc);
    void setSpatConv(const ConvParams& params);
    void setExpdConv(const ConvParams& params);
    void setProjConv(const ConvParams& params);
    void setFeConv(const ConvParams& params);
    void setDst(const Ref<Tensor>& dst);
    void setFeConvDst(const Ref<Tensor>& dst);
    void setFeConvDstB(const Ref<Tensor>& dst);

  protected:
    TensorDesc dstDesc;        // empty without an output
    TensorDesc feConvDstDesc;  // HWC; the device op pads it as its kernel needs
    TensorDesc feConvDstBDesc;
    Ref<Tensor> src;
    Ref<Tensor> upSrc;
    ConvParams spatConv;
    ConvParams expdConv;
    ConvParams projConv;
    ConvParams feConv;
    Ref<Tensor> dst;
    Ref<Tensor> feConvDst;
    Ref<Tensor> feConvDstB;
  };

OIDN_NAMESPACE_END
