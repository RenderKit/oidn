// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "tensor.h"

OIDN_NAMESPACE_BEGIN

  // Descriptor of a convolution with stride 1 and the same output size as the source: its source and its
  // weights, scale and bias, of which only a quantized convolution has a scale. All are undefined if a
  // block does not have the convolution.
  struct ConvDesc
  {
    TensorDesc srcDesc;
    TensorDesc weightDesc;
    TensorDesc scaleDesc; // per output channel
    TensorDesc biasDesc;

    // Whether the convolution exists
    oidn_inline explicit operator bool() const { return weightDesc.dataType != DataType::Undefined; }

    // Returns the descriptor of the output in the layout and data type of the source
    TensorDesc getDstDesc() const;
  };

  // The weights, scale and bias of a convolution
  struct ConvParams
  {
    Ref<Tensor> weight;
    Ref<Tensor> scale;
    Ref<Tensor> bias;
  };

  // Checks the shapes of a convolution: the weights read the channels of the source, and the scale, if
  // any, and the bias have one value per output channel
  void checkConvShapes(const ConvDesc& desc, const std::string& name);

  // Checks that the parameters of a convolution have the descriptors of the convolution
  void checkConvParams(const ConvParams& params, const ConvDesc& desc, const std::string& name);

OIDN_NAMESPACE_END
