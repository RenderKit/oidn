// Copyright 2022 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#define OIDN_ARCH_XEHPG

#include "sycl_engine.h"
#include "sycl_autoexposure.h"
#include "sycl_input_embed.h"
#include "sycl_input_pyramid.h"
#include "sycl_output_filter.h"
#include "sycl_disocclusion.h"
#include "sycl_conv_block.h"
#include "sycl_image_copy.h"

OIDN_NAMESPACE_BEGIN

  namespace xehpg
  {
    template Ref<Autoexposure> newSYCLAutoexposure(SYCLEngine* engine, const ImageDesc& srcDesc);
    template Ref<InputEmbed> newSYCLInputEmbed(SYCLEngine* engine, const InputEmbedDesc& desc);
    template Ref<InputPyramid> newSYCLInputPyramid(SYCLEngine* engine, const InputPyramidDesc& desc);
    template Ref<OutputFilter> newSYCLOutputFilter(SYCLEngine* engine, const OutputFilterDesc& desc);
    template Ref<Disocclusion> newSYCLDisocclusion(SYCLEngine* engine, const DisocclusionDesc& desc);
    template Ref<ConvBlock> newSYCLConvBlock(SYCLEngine* engine, const ConvBlockDesc& desc);
    template Ref<ImageCopy> newSYCLImageCopy(SYCLEngine* engine);
  }

OIDN_NAMESPACE_END