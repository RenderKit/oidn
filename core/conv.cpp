// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "conv.h"

OIDN_NAMESPACE_BEGIN

  TensorDesc ConvDesc::getDstDesc() const
  {
    return {TensorDims{weightDesc.getO(), srcDesc.getH(), srcDesc.getW()},
            TensorDims{weightDesc.getPaddedO(), srcDesc.getH(), srcDesc.getW()},
            srcDesc.layout,
            srcDesc.dataType};
  }

  void checkConvShapes(const ConvDesc& desc, const std::string& name)
  {
    if (desc.srcDesc.getRank() != 3)
      throw std::invalid_argument("invalid " + name + " source shape");
    if (desc.weightDesc.getRank() != 4 ||
        desc.weightDesc.getI() != desc.srcDesc.getC() ||
        desc.weightDesc.getPaddedI() != desc.srcDesc.getPaddedC())
      throw std::invalid_argument("invalid " + name + " weight shape");
    if (desc.scaleDesc.dataType != DataType::Undefined &&
        (desc.scaleDesc.getRank() != 1 ||
         desc.scaleDesc.getX() != desc.weightDesc.getO() ||
         desc.scaleDesc.getPaddedX() != desc.weightDesc.getPaddedO()))
      throw std::invalid_argument("invalid " + name + " scale shape");
    if (desc.biasDesc.getRank() != 1 ||
        desc.biasDesc.getX() != desc.weightDesc.getO() ||
        desc.biasDesc.getPaddedX() != desc.weightDesc.getPaddedO())
      throw std::invalid_argument("invalid " + name + " bias shape");
  }

  void checkConvParams(const ConvParams& params, const ConvDesc& desc, const std::string& name)
  {
    if (!params.weight || params.weight->getDesc() != desc.weightDesc)
      throw std::invalid_argument("invalid " + name + " weight");
    const bool hasScale = desc.scaleDesc.dataType != DataType::Undefined;
    if (bool(params.scale) != hasScale || (hasScale && params.scale->getDesc() != desc.scaleDesc))
      throw std::invalid_argument("invalid " + name + " scale");
    if (!params.bias || params.bias->getDesc() != desc.biasDesc)
      throw std::invalid_argument("invalid " + name + " bias");
  }

OIDN_NAMESPACE_END
