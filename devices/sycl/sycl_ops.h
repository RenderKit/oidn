// Copyright 2022 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/input_embed.h"
#include "core/input_pyramid.h"
#include "core/output_filter.h"
#include "core/disocclusion.h"
#include "core/conv_block.h"
#include "core/autoexposure.h"
#include "core/image_copy.h"

OIDN_NAMESPACE_BEGIN

  // The engine running the ops is their template parameter
  namespace xehpg
  {
    template<typename EngineT> Ref<InputEmbed> newSYCLInputEmbed(EngineT* engine, const InputEmbedDesc& desc);
    template<typename EngineT> Ref<InputPyramid> newSYCLInputPyramid(EngineT* engine, const InputPyramidDesc& desc);
    template<typename EngineT> Ref<OutputFilter> newSYCLOutputFilter(EngineT* engine, const OutputFilterDesc& desc);
    template<typename EngineT> Ref<Disocclusion> newSYCLDisocclusion(EngineT* engine, const DisocclusionDesc& desc);
    template<typename EngineT> Ref<ConvBlock> newSYCLConvBlock(EngineT* engine, const ConvBlockDesc& desc);
    template<typename EngineT> Ref<Autoexposure> newSYCLAutoexposure(EngineT* engine, const ImageDesc& srcDesc);
    template<typename EngineT> Ref<ImageCopy> newSYCLImageCopy(EngineT* engine);
    template<typename EngineT> void submitSYCLMemset(EngineT* engine, void* ptr, int value, size_t byteSize);
  }

#if defined(__linux__)
  namespace xehpc
  {
    template<typename EngineT> Ref<InputEmbed> newSYCLInputEmbed(EngineT* engine, const InputEmbedDesc& desc);
    template<typename EngineT> Ref<InputPyramid> newSYCLInputPyramid(EngineT* engine, const InputPyramidDesc& desc);
    template<typename EngineT> Ref<OutputFilter> newSYCLOutputFilter(EngineT* engine, const OutputFilterDesc& desc);
    template<typename EngineT> Ref<Disocclusion> newSYCLDisocclusion(EngineT* engine, const DisocclusionDesc& desc);
    template<typename EngineT> Ref<ConvBlock> newSYCLConvBlock(EngineT* engine, const ConvBlockDesc& desc);
    template<typename EngineT> Ref<Autoexposure> newSYCLAutoexposure(EngineT* engine, const ImageDesc& srcDesc);
    template<typename EngineT> Ref<ImageCopy> newSYCLImageCopy(EngineT* engine);
  }
#endif

  namespace xe2
  {
    template<typename EngineT> Ref<InputEmbed> newSYCLInputEmbed(EngineT* engine, const InputEmbedDesc& desc);
    template<typename EngineT> Ref<InputPyramid> newSYCLInputPyramid(EngineT* engine, const InputPyramidDesc& desc);
    template<typename EngineT> Ref<OutputFilter> newSYCLOutputFilter(EngineT* engine, const OutputFilterDesc& desc);
    template<typename EngineT> Ref<Disocclusion> newSYCLDisocclusion(EngineT* engine, const DisocclusionDesc& desc);
    template<typename EngineT> Ref<ConvBlock> newSYCLConvBlock(EngineT* engine, const ConvBlockDesc& desc);
    template<typename EngineT> Ref<Autoexposure> newSYCLAutoexposure(EngineT* engine, const ImageDesc& srcDesc);
    template<typename EngineT> Ref<ImageCopy> newSYCLImageCopy(EngineT* engine);
    template<typename EngineT> void submitSYCLMemset(EngineT* engine, void* ptr, int value, size_t byteSize);
  }

OIDN_NAMESPACE_END
