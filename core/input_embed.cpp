// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "input_embed.h"
#include "engine.h"
#include <cstdint>

OIDN_NAMESPACE_BEGIN

  InputEmbed::InputEmbed(Engine* engine, const InputEmbedDesc& desc)
    : InputEmbedDesc(desc)
  {
    if (srcDims.size() != 3)
      throw std::invalid_argument("invalid input embedding source shape");
    for (const TensorDesc* w : {&weightADesc, &weightBDesc})
    {
      if (w->getRank() != 4 || w->getH() != 1 || w->getW() != 1)
        throw std::invalid_argument("invalid input embedding conv_a/conv_b weight shape");
    }
    if (weightADesc.getI() != srcDims[0] || weightADesc.getPaddedI() < srcDims[0])
      throw std::invalid_argument("invalid input embedding conv_a weight input channels");
    // conv_b consumes what conv_a produces
    if (weightBDesc.getI() != weightADesc.getO())
      throw std::invalid_argument("input embedding conv_a and conv_b channel counts do not match");
    if (biasADesc.getRank() != 1 || biasADesc.getX() != weightADesc.getO() ||
        biasADesc.getPaddedX() < weightADesc.getPaddedO())
      throw std::invalid_argument("invalid input embedding conv_a bias shape");
    if (biasBDesc.getRank() != 1 || biasBDesc.getX() != weightBDesc.getO() ||
        biasBDesc.getPaddedX() < weightBDesc.getPaddedO())
      throw std::invalid_argument("invalid input embedding conv_b bias shape");

    // conv_b (1x1 -> O channels at full res) is followed by a pixel_unshuffle(2), which the fused
    // InputEmbed kernel performs at store time: each 2x2 full-res spatial block of the O conv_b
    // channels becomes ONE half-res pixel with 4*O channels (channel 4c+2i+j = conv_b channel c at
    // full-res offset (i,j)). So the U-Net input dst is HALF res with 4*O channels. 4*O (=128 for O=32)
    // is a multiple of the quant block (32), so it needs no further channel padding.
    const int unshufOC = int(4 * weightBDesc.getO());
    TensorDims dstDims {unshufOC, srcDims[1] / 2, srcDims[2] / 2};
    TensorDims dstPaddedDims {unshufOC, srcDims[1] / 2, srcDims[2] / 2};

    // The data type is the primary parameter; the layout is whatever the device blocks that type
    // into -- never inferred back from a layout.
    const DataType dataType = DataType::UInt8;
    const TensorLayout layout = engine->getDevice()->getTensorTraits(dataType).actLayout;
    dstDesc = {dstDims, dstPaddedDims, layout, dataType};

    // Temporal recurrence second output: the raw warped previous output (mainC ch FP16 chw, the
    // main AOV's channel count) at
    // output resolution. It carries the REAL image channels, not the 3 the network sees.
    // Row pitch padded to the 16-column SIMD width so the per-row block store fits.
    if (temporal)
    {
      const int outH = int(srcDims[1]);
      const int outW = int(srcDims[2]);
      const int paddedW = round_up(outW, 16);
      warpedPrevOutputDesc = {TensorDims{mainC, outH, outW}, TensorDims{mainC, outH, paddedW},
                              TensorLayout::chw, DataType::Float16};
      // HWC, unlike the warped prev output: all of a pixel's hidden channels are read and written
      // together, so interleaving them makes a 16-pixel row block one contiguous message per side
      // instead of one per channel.
      warpedPrevHiddenDesc = {TensorDims{hiddenC, outH, outW}, TensorDims{hiddenC, outH, paddedW},
                              TensorLayout::hwc, DataType::Float16};
    }

    setTile(0, 0, 0, 0, 0, 0);
  }

  void InputEmbed::setSrc(const Ref<Image>& color,
                          const Ref<Image>& albedo,
                          const Ref<Image>& specularAlbedo,
                          const Ref<Image>& normal,
                          const Ref<Image>& roughness,
                          const Ref<Image>& motionBack,
                          const Ref<Image>& exposure)
  {
    if (temporal)
    {
      // srcDims[0] also counts channels synthesized inside the kernel (disocclusion mask, depth slope,
      // resample coordinates, motion-vector speeds, and warped history), so it can't be derived from
      // the image count. Require color and motionBack; the rest of the AOVs are validated by the filter.
      if (!color || !motionBack)
        throw std::invalid_argument("invalid input embedding source");
    }
    else
    {
      int C = 0;
      if (color)  C += 3; // always broadcast to 3 channels
      if (albedo) C += 3;
      if (normal) C += 3;
      if (C != srcDims[0])
        throw std::invalid_argument("invalid input embedding source");
    }

    this->color          = color;
    this->albedo         = albedo;
    this->specularAlbedo = specularAlbedo;
    this->normal         = normal;
    this->roughness      = roughness;
    this->motionBack     = motionBack;
    this->exposure       = exposure;
    updateSrc();
  }

  void InputEmbed::setWeightA(const Ref<Tensor>& weight)
  {
    if (!weight || weight->getDesc() != weightADesc)
      throw std::invalid_argument("invalid input embedding conv_a weight");

    this->weightA = weight;
    updateWeight();
  }

  void InputEmbed::setBiasA(const Ref<Tensor>& bias)
  {
    if (!bias || bias->getDesc() != biasADesc)
      throw std::invalid_argument("invalid input embedding conv_a bias");

    this->biasA = bias;
    updateBias();
  }

  void InputEmbed::setWeightB(const Ref<Tensor>& weight)
  {
    if (!weight || weight->getDesc() != weightBDesc)
      throw std::invalid_argument("invalid input embedding conv_b weight");

    this->weightB = weight;
    updateWeight();
  }

  void InputEmbed::setBiasB(const Ref<Tensor>& bias)
  {
    if (!bias || bias->getDesc() != biasBDesc)
      throw std::invalid_argument("invalid input embedding conv_b bias");

    this->biasB = bias;
    updateBias();
  }

  void InputEmbed::setDst(const Ref<Tensor>& dst)
  {
    if (!dst || dst->getDesc() != dstDesc)
      throw std::invalid_argument("invalid input embedding destination");

    this->dst = dst;
  }

  void InputEmbed::setDilatedMotionDisoccSlope(const Ref<Tensor>& dilatedMotionDisoccSlope)
  {
    // Only the format is checked: the size, the input resolution, is not known here
    if (!temporal || !dilatedMotionDisoccSlope || dilatedMotionDisoccSlope->getRank() != 3 ||
        dilatedMotionDisoccSlope->getC() != 4 ||
        dilatedMotionDisoccSlope->getLayout() != TensorLayout::hwc ||
        dilatedMotionDisoccSlope->getDataType() != DataType::Float16)
      throw std::invalid_argument("invalid input embedding combined motion/disocc/slope tensor");
    this->dilatedMotionDisoccSlope = dilatedMotionDisoccSlope;
  }

  void InputEmbed::setHistory(const Ref<Tensor>& historyOutput, const Ref<Tensor>& historyHidden)
  {
    if (!temporal)
      throw std::logic_error("history is only valid for the temporal input embedding");

    const int outH = int(warpedPrevOutputDesc.getH());
    const int outW = int(warpedPrevOutputDesc.getW());
    const int paddedW = round_up(outW, 16);
    const TensorDesc expectedHistoryDesc{
      TensorDims{4, outH, outW}, TensorDims{4, outH, paddedW},
      TensorLayout::hwc, DataType::Float16};

    if (!historyOutput || !historyHidden ||
        historyOutput->getDesc() != expectedHistoryDesc ||
        historyHidden->getDesc() != expectedHistoryDesc ||
        reinterpret_cast<uintptr_t>(historyOutput->getPtr()) % alignof(uint32_t) != 0 ||
        reinterpret_cast<uintptr_t>(historyHidden->getPtr()) % alignof(uint32_t) != 0)
      throw std::invalid_argument("invalid input embedding history tensor");
    this->historyOutput = historyOutput;
    this->historyHidden = historyHidden;
  }

  void InputEmbed::setWarpedPrevHidden(const Ref<Tensor>& warpedPrevHidden)
  {
    if (!warpedPrevHidden || warpedPrevHidden->getDesc() != warpedPrevHiddenDesc)
      throw std::invalid_argument("invalid input embedding warped previous hidden state");
    this->warpedPrevHidden = warpedPrevHidden;
  }

  void InputEmbed::setWarpedPrevOutput(const Ref<Tensor>& warpedPrevOutput)
  {
    if (!warpedPrevOutput || warpedPrevOutput->getDesc() != warpedPrevOutputDesc)
      throw std::invalid_argument("invalid input embedding warped previous output");
    this->warpedPrevOutput = warpedPrevOutput;
  }

  void InputEmbed::setTile(int hSrc, int wSrc, int hDst, int wDst, int H, int W)
  {
    tile.hSrcBegin = hSrc;
    tile.wSrcBegin = wSrc;
    tile.hDstBegin = hDst;
    tile.wDstBegin = wDst;
    tile.H = H;
    tile.W = W;
  }

  void InputEmbed::setResample(float jitterX, float jitterY, float invScaleX, float invScaleY,
                               float motionScaleX, float motionScaleY)
  {
    assert(jitterX >= -0.5f && jitterX <= 0.5f && jitterY >= -0.5f && jitterY <= 0.5f);
    assert(invScaleX > 0.f && invScaleX <= 1.f && invScaleY > 0.f && invScaleY <= 1.f);
    this->jitterX      = jitterX;
    this->jitterY      = jitterY;
    this->invScaleX    = invScaleX;
    this->invScaleY    = invScaleY;
    this->motionScaleX = motionScaleX;
    this->motionScaleY = motionScaleY;
  }

  void InputEmbed::check()
  {
    if (!getMainSrc() || !weightA || !biasA || !weightB || !biasB || !dst)
      throw std::logic_error("input embedding source/weight/bias/destination not set");
    if (temporal && (!dilatedMotionDisoccSlope || !historyOutput || !historyHidden ||
                     !warpedPrevOutput || !warpedPrevHidden))
      throw std::logic_error("temporal input embedding recurrence tensors not set");
    // The tile (hDstBegin, H, W) is in the FULL-res conv_b output space, but the dst is the
    // pixel_unshuffle(2) output -- HALF that resolution. So the full-res tile must fit the
    // reconstructed full-res dst space (2 * the half-res dst dims).
    if (tile.hDstBegin + tile.H > 2 * dst->getH() ||
        tile.wDstBegin + tile.W > 2 * dst->getW())
      throw std::out_of_range("input embedding destination out of bounds");
    // For the temporal variant the low-res AOVs are gathered via a resample that clamps to the
    // image bounds, so the dst (output-resolution) tile is allowed to exceed the src resolution.
    if (!temporal &&
        (tile.hSrcBegin + tile.H > getMainSrc()->getH() ||
         tile.wSrcBegin + tile.W > getMainSrc()->getW()))
      throw std::out_of_range("input embedding source out of bounds");
  }

OIDN_NAMESPACE_END
