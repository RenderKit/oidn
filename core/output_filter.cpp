// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "output_filter.h"
#include <cstdint>

OIDN_NAMESPACE_BEGIN

  OutputFilter::OutputFilter(const OutputFilterDesc& desc)
    : OutputFilterDesc(desc)
  {
    // The fine pyramid level carries the REAL image channel count (1-4); it is the authoritative
    // C for this op, and the coarse/dst tensors below must agree with it.
    if (fineDesc.getRank() != 3 || fineDesc.getC() < 1 || fineDesc.getC() > 4)
      throw std::invalid_argument("invalid output filter fine descriptor");
    if (featuresDesc.getRank() != 3)
      throw std::invalid_argument("invalid output filter features descriptor");
    // The feature channel count follows from the filter size: K*K softmax taps, plus the 4 learned
    // upsampling taps and blend weight on every level but the coarsest. A mismatch means the weights
    // and the runtime disagree about the model, so fail here rather than read garbage channels.
    const int expectedFeatC = filterK * filterK
      + (variant != OutputFilterVariant::Coarsest ? upsampleC + blendC : 0);
    if (int(featuresDesc.getC()) != expectedFeatC)
      throw std::invalid_argument("a " + std::to_string(filterK) + "x" + std::to_string(filterK) +
                                  " kernel-prediction filter needs " + std::to_string(expectedFeatC) +
                                  " feature channels, but the weights supply " +
                                  std::to_string(featuresDesc.getC()));
    if (variant != OutputFilterVariant::Coarsest)
    {
      if (coarseDesc.getRank() != 3 || coarseDesc.getC() != fineDesc.getC())
        throw std::invalid_argument("invalid output filter coarse descriptor");
    }
    if (variant != OutputFilterVariant::Finest)
    {
      if (dstDesc.getRank() != 3 || dstDesc.getC() != fineDesc.getC())
        throw std::invalid_argument("invalid output filter destination tensor descriptor");
    }
    if (storeHistory)
    {
      if (variant != OutputFilterVariant::Finest)
        throw std::invalid_argument("only the finest output filter can store history");

      const int outH = int(fineDesc.getH());
      const int outW = int(fineDesc.getW());
      const int paddedW = round_up(outW, 16);
      const TensorDesc expectedHistoryDesc{
        TensorDims{4, outH, outW}, TensorDims{4, outH, paddedW},
        TensorLayout::hwc, DataType::Float16};
      if (historyDesc != expectedHistoryDesc)
        throw std::invalid_argument("invalid output filter history descriptor");
    }
  }

  void OutputFilter::setFine(const Ref<Tensor>& tensor)
  {
    if (!tensor || tensor->getDesc() != fineDesc)
      throw std::invalid_argument("invalid output filter fine tensor");
    fine = tensor;
  }

  void OutputFilter::setFeatures(const Ref<Tensor>& tensor)
  {
    if (!tensor || tensor->getDesc() != featuresDesc)
      throw std::invalid_argument("invalid output filter features tensor");
    features = tensor;
  }

  void OutputFilter::setCoarse(const Ref<Tensor>& tensor)
  {
    if (variant == OutputFilterVariant::Coarsest)
      throw std::logic_error("coarsest output filter has no coarse input");
    if (!tensor || tensor->getDesc() != coarseDesc)
      throw std::invalid_argument("invalid output filter coarse tensor");
    coarse = tensor;
  }

  void OutputFilter::setDst(const Ref<Tensor>& tensor)
  {
    if (variant == OutputFilterVariant::Finest)
      throw std::logic_error("finest output filter writes to an image, not a tensor");
    if (!tensor || tensor->getDesc() != dstDesc)
      throw std::invalid_argument("invalid output filter destination tensor");
    dst = tensor;
  }

  void OutputFilter::setDstImage(const Ref<Image>& image)
  {
    if (variant != OutputFilterVariant::Finest)
      throw std::logic_error("only the finest output filter writes to an image");
    if (!image)
      throw std::invalid_argument("invalid output filter destination image");
    dstImage = image;
  }

  void OutputFilter::setHistory(const Ref<Tensor>& history)
  {
    if (!storeHistory)
      throw std::logic_error("output filter is not configured to store history");
    if (!history || history->getDesc() != historyDesc ||
        reinterpret_cast<uintptr_t>(history->getPtr()) % alignof(uint32_t) != 0)
      throw std::invalid_argument("invalid output filter history tensor");
    this->history = history;
  }

  void OutputFilter::check()
  {
    if (!fine) throw std::logic_error("output filter fine not set");
    if (!features) throw std::logic_error("output filter features not set");
    if (variant != OutputFilterVariant::Coarsest && !coarse)
      throw std::logic_error("output filter coarse not set");
    if (variant == OutputFilterVariant::Finest)
    {
      if (!dstImage) throw std::logic_error("output filter destination image not set");
    }
    else
    {
      if (!dst) throw std::logic_error("output filter destination tensor not set");
    }
    if (storeHistory && !history)
      throw std::logic_error("output filter history tensor not set");
  }

OIDN_NAMESPACE_END
