// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "sycl_texture.h"
#include "sycl_engine.h"
#include <sycl/ext/oneapi/backend/level_zero.hpp>

OIDN_NAMESPACE_BEGIN

  namespace
  {
    ze_image_format_layout_t getFormatLayout(TextureFormat format)
    {
      switch (format)
      {
      case TextureFormat::R32Float:     return ZE_IMAGE_FORMAT_LAYOUT_32;
      case TextureFormat::RG32Float:    return ZE_IMAGE_FORMAT_LAYOUT_32_32;
      case TextureFormat::RGBA32Float:  return ZE_IMAGE_FORMAT_LAYOUT_32_32_32_32;
      case TextureFormat::R16Float:
      case TextureFormat::R16UNorm:
      case TextureFormat::R16SNorm:     return ZE_IMAGE_FORMAT_LAYOUT_16;
      case TextureFormat::RG16Float:
      case TextureFormat::RG16UNorm:
      case TextureFormat::RG16SNorm:    return ZE_IMAGE_FORMAT_LAYOUT_16_16;
      case TextureFormat::RGBA16Float:
      case TextureFormat::RGBA16UNorm:
      case TextureFormat::RGBA16SNorm:  return ZE_IMAGE_FORMAT_LAYOUT_16_16_16_16;
      case TextureFormat::R8UNorm:
      case TextureFormat::R8SNorm:      return ZE_IMAGE_FORMAT_LAYOUT_8;
      case TextureFormat::RG8UNorm:
      case TextureFormat::RG8SNorm:     return ZE_IMAGE_FORMAT_LAYOUT_8_8;
      case TextureFormat::RGBA8UNorm:
      case TextureFormat::RGBA8SNorm:   return ZE_IMAGE_FORMAT_LAYOUT_8_8_8_8;
      case TextureFormat::RGB10A2UNorm: return ZE_IMAGE_FORMAT_LAYOUT_10_10_10_2;
      default:
        throw Exception(Error::InvalidArgument, "invalid texture format");
      }
    }

    ze_image_format_type_t getFormatType(TextureFormat format)
    {
      switch (format)
      {
      case TextureFormat::R32Float:
      case TextureFormat::RG32Float:
      case TextureFormat::RGBA32Float:
      case TextureFormat::R16Float:
      case TextureFormat::RG16Float:
      case TextureFormat::RGBA16Float: return ZE_IMAGE_FORMAT_TYPE_FLOAT;
      case TextureFormat::R16SNorm:
      case TextureFormat::RG16SNorm:
      case TextureFormat::RGBA16SNorm:
      case TextureFormat::R8SNorm:
      case TextureFormat::RG8SNorm:
      case TextureFormat::RGBA8SNorm:  return ZE_IMAGE_FORMAT_TYPE_SNORM;
      default:                         return ZE_IMAGE_FORMAT_TYPE_UNORM;
      }
    }

    // Number of channels and pixel size in bytes of the supported channel layouts
    int getLayoutC(ze_image_format_layout_t layout)
    {
      switch (layout)
      {
      case ZE_IMAGE_FORMAT_LAYOUT_32:
      case ZE_IMAGE_FORMAT_LAYOUT_16:
      case ZE_IMAGE_FORMAT_LAYOUT_8:          return 1;
      case ZE_IMAGE_FORMAT_LAYOUT_32_32:
      case ZE_IMAGE_FORMAT_LAYOUT_16_16:
      case ZE_IMAGE_FORMAT_LAYOUT_8_8:        return 2;
      default:                                return 4;
      }
    }

    size_t getLayoutByteSize(ze_image_format_layout_t layout)
    {
      switch (layout)
      {
      case ZE_IMAGE_FORMAT_LAYOUT_8:          return 1;
      case ZE_IMAGE_FORMAT_LAYOUT_16:
      case ZE_IMAGE_FORMAT_LAYOUT_8_8:        return 2;
      case ZE_IMAGE_FORMAT_LAYOUT_32_32:
      case ZE_IMAGE_FORMAT_LAYOUT_16_16_16_16: return 8;
      case ZE_IMAGE_FORMAT_LAYOUT_32_32_32_32: return 16;
      default:                                return 4;
      }
    }
  }

  SYCLTexture::SYCLTexture(SYCLEngine* engine, ExternalMemoryTypeFlags handleType, void* handle, const void* name,
                           TextureFormat format, size_t W, size_t H, int C)
    : Texture(engine->getDevice())
  {
    if (handleType & ExternalMemoryTypeFlag::Dedicated)
      handleType ^= ExternalMemoryTypeFlag::Dedicated; // the memory must be dedicated to the texture anyway

    ze_external_memory_type_flags_t zeHandleType;
    if (handleType == ExternalMemoryTypeFlag::OpaqueWin32)
      zeHandleType = ZE_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32;
    else if (handleType == ExternalMemoryTypeFlag::D3D12Resource)
      zeHandleType = ZE_EXTERNAL_MEMORY_TYPE_FLAG_D3D12_RESOURCE;
    else
      throw Exception(Error::InvalidArgument, "external memory type not supported for textures by the device");

    const ze_image_format_layout_t layout = getFormatLayout(format);
    const int formatC = getLayoutC(layout);
    if (C < 0 || C > formatC)
      throw Exception(Error::InvalidArgument, "invalid number of texture channels");

    ze_device_image_properties_t imageProps{};
    imageProps.stype = ZE_STRUCTURE_TYPE_DEVICE_IMAGE_PROPERTIES;
    if (zeDeviceGetImageProperties(engine->getZeDevice(), &imageProps) != ZE_RESULT_SUCCESS)
      throw Exception(Error::Unknown, "failed to get the image properties of the device");
    if (W == 0 || H == 0 || W > imageProps.maxImageDims2D || H > imageProps.maxImageDims2D)
      throw Exception(Error::InvalidArgument, "invalid texture size");

    ze_external_memory_import_win32_handle_t importDesc{};
    importDesc.stype  = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_WIN32;
    importDesc.flags  = zeHandleType;
    importDesc.handle = handle;
    importDesc.name   = name;

    // Missing channels are read as 0, except alpha as 1
    ze_image_desc_t imageDesc{};
    imageDesc.stype         = ZE_STRUCTURE_TYPE_IMAGE_DESC;
    imageDesc.pNext         = &importDesc;
    imageDesc.flags         = ZE_IMAGE_FLAG_KERNEL_WRITE;
    imageDesc.type          = ZE_IMAGE_TYPE_2D;
    imageDesc.format.layout = layout;
    imageDesc.format.type   = getFormatType(format);
    imageDesc.format.x      = ZE_IMAGE_FORMAT_SWIZZLE_R;
    imageDesc.format.y      = formatC > 1 ? ZE_IMAGE_FORMAT_SWIZZLE_G : ZE_IMAGE_FORMAT_SWIZZLE_0;
    imageDesc.format.z      = formatC > 2 ? ZE_IMAGE_FORMAT_SWIZZLE_B : ZE_IMAGE_FORMAT_SWIZZLE_0;
    imageDesc.format.w      = formatC > 3 ? ZE_IMAGE_FORMAT_SWIZZLE_A : ZE_IMAGE_FORMAT_SWIZZLE_1;
    imageDesc.width         = W;
    imageDesc.height        = uint32_t(H);
    imageDesc.depth         = 1;

    ze_context_handle_t zeContext = static_cast<SYCLDevice*>(engine->getDevice())->getZeContext();
    if (zeImageCreate(zeContext, engine->getZeDevice(), &imageDesc, &zeImage) != ZE_RESULT_SUCCESS)
      throw Exception(Error::InvalidOperation, "failed to import external memory");

    try
    {
      // Level Zero takes the layout and size of the image from the imported resource
      ze_image_memory_properties_exp_t memoryProps{};
      memoryProps.stype = ZE_STRUCTURE_TYPE_IMAGE_MEMORY_EXP_PROPERTIES;
      if (zeImageGetMemoryPropertiesExp(zeImage, &memoryProps) != ZE_RESULT_SUCCESS)
        throw Exception(Error::Unknown, "failed to get the memory properties of the texture");
      if (memoryProps.rowPitch < W * getLayoutByteSize(layout) || memoryProps.size / memoryProps.rowPitch < H)
        throw Exception(Error::InvalidArgument, "texture size exceeds the size of the external memory");

      // The channel order and type of the SYCL image are not used by the typed messages
      sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero, sycl::image<2>> imageInput;
      imageInput.ZeImageHandle = zeImage;
      imageInput.ChanOrder     = sycl::image_channel_order::rgba;
      imageInput.ChanType      = sycl::image_channel_type::fp32;
      imageInput.Range         = sycl::range<2>(W, H);
      imageInput.Ownership     = sycl::ext::oneapi::level_zero::ownership::keep;
      image = sycl::make_image<sycl::backend::ext_oneapi_level_zero, 2>(
        imageInput, engine->getSYCLQueue().get_context(), sycl::event());
    }
    catch (...)
    {
      zeImageDestroy(zeImage);
      throw;
    }

    this->C  = C > 0 ? C : formatC;
    this->H  = int(H);
    this->W  = int(W);
    readable = true;
    writable = true;
  }

  SYCLTexture::~SYCLTexture()
  {
    // Waits for the commands accessing the image
    image.reset();
    zeImageDestroy(zeImage);
  }

OIDN_NAMESPACE_END
