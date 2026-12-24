// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "texture_context.h"
#if defined(OIDN_APPS_D3D12_TEXTURES)
  #include "d3d12_textures.h"
#endif
#if defined(OIDN_DEVICE_VULKAN)
  #include "vulkan_textures.h"
#endif
#include <stdexcept>

OIDN_NAMESPACE_BEGIN

  int TextureContext::getTextureC(const ImageBuffer& image)
  {
    return image.getC() == 3 ? 4 : int(image.getC());
  }

  void TextureContext::packTexels(const ImageBuffer& image, char* texels, size_t rowPitch)
  {
    const int textureC = getTextureC(image);
    const bool float16 = image.getDataType() == DataType::Float16;
    for (size_t h = 0; h < image.getH(); ++h)
    {
      char* row = texels + h * rowPitch;
      for (size_t w = 0; w < image.getW(); ++w)
      {
        for (int c = 0; c < textureC; ++c)
        {
          const float value = (size_t(c) < image.getC()) ? image.get<float>(h, w, c) : (c == 3 ? 1.f : 0.f);
          if (float16)
            reinterpret_cast<half*>(row)[w * textureC + c] = half(value);
          else
            reinterpret_cast<float*>(row)[w * textureC + c] = value;
        }
      }
    }
  }

  void TextureContext::unpackTexels(const char* texels, size_t rowPitch, ImageBuffer& image)
  {
    const int textureC = getTextureC(image);
    const bool float16 = image.getDataType() == DataType::Float16;
    for (size_t h = 0; h < image.getH(); ++h)
    {
      const char* row = texels + h * rowPitch;
      for (size_t w = 0; w < image.getW(); ++w)
      {
        for (size_t c = 0; c < image.getC(); ++c)
        {
          if (float16)
            image.set(h, w, c, reinterpret_cast<const half*>(row)[w * textureC + c]);
          else
            image.set(h, w, c, reinterpret_cast<const float*>(row)[w * textureC + c]);
        }
      }
    }
  }

  std::unique_ptr<TextureContext> newTextureContext(DeviceType deviceType)
  {
    switch (deviceType)
    {
  #if defined(OIDN_APPS_D3D12_TEXTURES)
    case DeviceType::D3D12:
    case DeviceType::SYCL:
      return std::make_unique<D3D12TextureContext>(deviceType);
  #endif
  #if defined(OIDN_DEVICE_VULKAN)
    case DeviceType::Vulkan:
      return std::make_unique<VulkanTextureContext>();
  #endif
    default:
      throw std::runtime_error("textures are supported only by D3D12, Vulkan and SYCL devices");
    }
  }

OIDN_NAMESPACE_END
