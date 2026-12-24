// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "conv_block.h"

OIDN_NAMESPACE_BEGIN

  namespace
  {
    // Checks the shapes of a convolution of the block, which must be quantized
    void checkConv(const ConvDesc& conv, const std::string& name)
    {
      checkConvShapes(conv, name);
      if (conv.scaleDesc.dataType == DataType::Undefined)
        throw std::invalid_argument(name + " has no scale: the convolutions of a block must be quantized");
    }

    // Sets the parameters of a convolution of the block, which must match its descriptor
    void setConv(ConvParams& conv, const ConvDesc& desc, const ConvParams& params, const std::string& name)
    {
      if (!desc)
        throw std::logic_error(name + " set on a convolution block without it");
      checkConvParams(params, desc, name);
      conv = params;
    }
  }

  ConvBlock::ConvBlock(const ConvBlockDesc& desc)
    : ConvBlockDesc(desc)
  {
    // The source of the block is that of the spatial convolution
    checkConv(spatConvDesc, "spat_conv");
    const TensorDesc& srcDesc = spatConvDesc.srcDesc;

    // The upsampled source is added to the source, so it has its channels
    if (hasUpSrc())
    {
      if (upSrcDesc.getRank() != 3 ||
          upSrcDesc.layout != srcDesc.layout || upSrcDesc.dataType != srcDesc.dataType ||
          upSrcDesc.getH() * 2 != srcDesc.getH() || upSrcDesc.getW() * 2 != srcDesc.getW())
        throw std::invalid_argument("invalid convolution block upsampled source shape");
      if (upSrcDesc.getC() != srcDesc.getC() || upSrcDesc.getPaddedC() != srcDesc.getPaddedC())
        throw std::invalid_argument("the upsampled source of a convolution block must have the channels "
                                    "of the source");
    }

    // The pointwise convolutions are chained on the output of the spatial one: each reads the output
    // of the previous one
    const ConvDesc* lastConvDesc = &spatConvDesc;
    const auto checkPwConv = [&](const ConvDesc& conv, const std::string& name)
    {
      checkConv(conv, name);
      if (conv.srcDesc != lastConvDesc->getDstDesc())
        throw std::invalid_argument(name + " must read the output of the convolution before it");
      if (conv.weightDesc.getH() != 1 || conv.weightDesc.getW() != 1)
        throw std::invalid_argument("invalid " + name + " weight shape");
    };

    if (hasExpdConv())
    {
      checkPwConv(expdConvDesc, "expd_conv");
      lastConvDesc = &expdConvDesc;
    }
    if (hasProjConv())
    {
      if (!hasExpdConv())
        throw std::invalid_argument("proj_conv needs expd_conv");
      checkPwConv(projConvDesc, "proj_conv");
      if (projConvDesc.getDstDesc() != spatConvDesc.getDstDesc())
        throw std::invalid_argument("proj_conv needs the output channels of spat_conv");
      if (!(projConvResScale > 0.f))
        throw std::invalid_argument("invalid residual scale of proj_conv");
      lastConvDesc = &projConvDesc;
    }
    else if (projConvResScale != 0.f)
      throw std::invalid_argument("a residual scale without proj_conv");

    // The output of the block: that of its last convolution before the feature head
    if (hasDst())
    {
      dstDesc = lastConvDesc->getDstDesc();
      if (pool)
      {
        if (srcDesc.getH() % 2 != 0 || srcDesc.getW() % 2 != 0)
          throw std::invalid_argument("invalid pooling source shape");
        dstDesc.dims[1] /= 2;
        dstDesc.dims[2] /= 2;
        dstDesc.paddedDims[1] /= 2;
        dstDesc.paddedDims[2] /= 2;
      }
    }
    else if (!hasFeConv())
      throw std::invalid_argument("expd_conv without proj_conv needs fe_conv");
    else if (pool)
      throw std::invalid_argument("a convolution block without an output cannot pool it");

    if (hasFeConv())
    {
      checkPwConv(feConvDesc, "fe_conv");

      // The features are stored as 8-bit floating-point codes (E3M4, see the device kernels) in HWC
      // layout: the channels of a pixel are contiguous, so that the kernel stores a row of all
      // channels as one block (per-channel stores are inefficient, especially on Xe-HPG, which has
      // no 2D block stores), and the consumers gather the channels of a pixel at once. The device op
      // pads the width and the channels as its kernel needs.
      //
      // The convolution is followed by a 2x pixel shuffle, which the kernel does when it stores:
      // feature c of pixel (2h + i, 2w + j) is raw channel feConvShuffleC * c + 2i + j of pixel (h, w)
      if (feConvDesc.weightDesc.getO() % feConvShuffleC != 0)
        throw std::invalid_argument("fe_conv output channels must be whole pixel shuffled features");
      const int featC = feConvDesc.weightDesc.getO() / feConvShuffleC;
      const int featH = srcDesc.getH() * 2;
      const int featW = srcDesc.getW() * 2;

      // The stored codes are only repartitioned by the split
      if (hasFeConvSplit())
      {
        if (feConvSplitB <= 0 || feConvSplitA + feConvSplitB != featC)
          throw std::invalid_argument("the sizes of the fe_conv split must be positive and sum to the "
                                      "feature count");
        feConvDstDesc  = {TensorDims{feConvSplitA, featH, featW}, TensorLayout::hwc, DataType::Int8};
        feConvDstBDesc = {TensorDims{feConvSplitB, featH, featW}, TensorLayout::hwc, DataType::Int8};
      }
      else
      {
        if (feConvSplitA != 0 || feConvSplitB != 0)
          throw std::invalid_argument("invalid sizes of the fe_conv split");
        feConvDstDesc = {TensorDims{featC, featH, featW}, TensorLayout::hwc, DataType::Int8};
      }
    }
    else if (feConvSplitA != 0 || feConvSplitB != 0)
      throw std::invalid_argument("a feature split without fe_conv");
  }

  void ConvBlock::setSrc(const Ref<Tensor>& src)
  {
    if (!src || src->getDesc() != spatConvDesc.srcDesc)
      throw std::invalid_argument("invalid convolution block source");
    this->src = src;
  }

  void ConvBlock::setUpSrc(const Ref<Tensor>& upSrc)
  {
    if (!hasUpSrc())
      throw std::logic_error("upsampled source set on a convolution block without one");
    if (!upSrc || upSrc->getDesc() != upSrcDesc)
      throw std::invalid_argument("invalid convolution block upsampled source");
    this->upSrc = upSrc;
  }

  void ConvBlock::setSpatConv(const ConvParams& params)
  {
    setConv(spatConv, spatConvDesc, params, "spat_conv");
  }

  void ConvBlock::setExpdConv(const ConvParams& params)
  {
    setConv(expdConv, expdConvDesc, params, "expd_conv");
  }

  void ConvBlock::setProjConv(const ConvParams& params)
  {
    setConv(projConv, projConvDesc, params, "proj_conv");
  }

  void ConvBlock::setFeConv(const ConvParams& params)
  {
    setConv(feConv, feConvDesc, params, "fe_conv");
  }

  void ConvBlock::setDst(const Ref<Tensor>& dst)
  {
    if (!hasDst())
      throw std::logic_error("destination set on a convolution block without an output");
    if (!dst || dst->getDesc() != dstDesc)
      throw std::invalid_argument("invalid convolution block destination");
    this->dst = dst;
  }

  void ConvBlock::setFeConvDst(const Ref<Tensor>& dst)
  {
    if (!hasFeConv())
      throw std::logic_error("fe_conv destination set on a convolution block without fe_conv");
    if (!dst || dst->getDesc() != feConvDstDesc)
      throw std::invalid_argument("invalid fe_conv destination");
    feConvDst = dst;
  }

  void ConvBlock::setFeConvDstB(const Ref<Tensor>& dst)
  {
    if (!hasFeConvSplit())
      throw std::logic_error("second fe_conv destination set on a convolution block without a split");
    if (!dst || dst->getDesc() != feConvDstBDesc)
      throw std::invalid_argument("invalid second fe_conv destination");
    feConvDstB = dst;
  }

OIDN_NAMESPACE_END
