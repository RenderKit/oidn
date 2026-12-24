// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "input_pyramid.h"

OIDN_NAMESPACE_BEGIN

  InputPyramid::InputPyramid(const InputPyramidDesc& desc)
    : InputPyramidDesc(desc)
  {
    for (int i = 0; i < 5; ++i)
      if (pyramidDesc[i].getRank() != 3)
        throw std::invalid_argument("invalid pyramid level descriptor");
    if (imageH <= 0 || imageW <= 0 ||
        imageH > pyramidDesc[0].getH() || imageW > pyramidDesc[0].getW())
      throw std::invalid_argument("invalid pyramid logical image dimensions");
  }

  void InputPyramid::setColor(const Ref<Image>& color)
  {
    if (!color)
      throw std::invalid_argument("invalid pyramid color image");
    this->color = color;
  }

  void InputPyramid::setPyramid(int level, const Ref<Tensor>& tensor)
  {
    if (level < 0 || level >= 5)
      throw std::out_of_range("invalid pyramid level");
    if (!tensor || tensor->getDesc() != pyramidDesc[level])
      throw std::invalid_argument("invalid pyramid tensor");
    pyramid[level] = tensor;
  }

  void InputPyramid::setFeatures(const Ref<Tensor>& features)
  {
    if (!features || features->getDesc() != featuresDesc)
      throw std::invalid_argument("invalid pyramid features tensor");
    this->features = features;
  }

  void InputPyramid::setWarpedPrevOutput(const Ref<Tensor>& warpedPrevOutput)
  {
    // The tensor is the InputEmbed op's warped-prev-output (FP16 chw at output res) and carries
    // the real image channels, so it must match the pyramid's own channel count. Validate the
    // essential properties (the exact padded desc is owned by the InputEmbed op).
    if (!warpedPrevOutput || warpedPrevOutput->getRank() != 3 ||
        warpedPrevOutput->getC() != pyramidDesc[0].getC() ||
        warpedPrevOutput->getLayout() != TensorLayout::chw ||
        warpedPrevOutput->getDataType() != DataType::Float16)
      throw std::invalid_argument("invalid pyramid warped previous output tensor");
    this->warpedPrevOutput = warpedPrevOutput;
  }

  void InputPyramid::setWarpedPrevHidden(const Ref<Tensor>& warpedPrevHidden)
  {
    if (!warpedPrevHidden || warpedPrevHidden->getRank() != 3 ||
        warpedPrevHidden->getH() != pyramidDesc[0].getH() ||
        warpedPrevHidden->getW() != pyramidDesc[0].getW() ||
        warpedPrevHidden->getLayout() != TensorLayout::hwc ||
        warpedPrevHidden->getDataType() != DataType::Float16)
      throw std::invalid_argument("invalid pyramid warped previous hidden tensor");
    this->warpedPrevHidden = warpedPrevHidden;
  }

  void InputPyramid::setHistoryHidden(const Ref<Tensor>& historyHidden)
  {
    if (!historyHidden || historyHidden->getRank() != 3 ||
        historyHidden->getH() != pyramidDesc[0].getH() ||
        historyHidden->getW() != pyramidDesc[0].getW() ||
        historyHidden->getLayout() != TensorLayout::hwc ||
        historyHidden->getDataType() != DataType::Float16)
      throw std::invalid_argument("invalid pyramid hidden history tensor");
    this->historyHidden = historyHidden;
  }

  void InputPyramid::setResample(float jitterX, float jitterY, float invScaleX, float invScaleY)
  {
    assert(jitterX >= -0.5f && jitterX <= 0.5f && jitterY >= -0.5f && jitterY <= 0.5f);
    assert(invScaleX > 0.f && invScaleX <= 1.f && invScaleY > 0.f && invScaleY <= 1.f);
    this->jitterX   = jitterX;
    this->jitterY   = jitterY;
    this->invScaleX = invScaleX;
    this->invScaleY = invScaleY;
  }

  void InputPyramid::setAccumScale(float scale)
  {
    // Scaling the predicted weight is how the blend is bounded and, at 0, skipped; the kernels take
    // a scale rather than a flag so the blend stays branch-free.
    assert(scale >= 0.f && scale <= 1.f);
    accumScale = scale;
  }

  void InputPyramid::check()
  {
    if (!color)
      throw std::logic_error("pyramid color image not set");
    if (temporal && !features)
      throw std::logic_error("pyramid features tensor not set");
    if (temporal && !warpedPrevOutput)
      throw std::logic_error("pyramid warped previous output tensor not set");
    if (temporal && (!warpedPrevHidden || !historyHidden))
      throw std::logic_error("pyramid hidden state tensors not set");
    for (int i = 0; i < 5; ++i)
      if (!pyramid[i])
        throw std::logic_error("pyramid level not set");
  }

OIDN_NAMESPACE_END
