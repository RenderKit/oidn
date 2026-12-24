// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "image_buffer.h"
#include <memory>

OIDN_NAMESPACE_BEGIN

  // Graphics API device of an app passing its filter images in textures, which it fills and reads back
  class TextureContext
  {
  public:
    // Texture holding an image, in the layout or state filters read (input) or write (output) it in
    class Texture
    {
    public:
      virtual ~Texture() = default;
    };

    virtual ~TextureContext() = default;

    // Creates a device on the graphics API device
    virtual DeviceRef newDevice() = 0;

    // Creates a texture holding an image with the size, channels and data type of the specified one
    virtual std::shared_ptr<Texture> newTexture(const ImageBuffer& image, bool output) = 0;

    // Creates a shared texture of the device from the first numChannels channels of the texture
    virtual TextureRef shareTexture(const DeviceRef& device, const Texture& texture, int numChannels) = 0;

    // Copies the host data of the image to the texture, or the texture to the host data of the image
    virtual void write(Texture& texture, const ImageBuffer& image) = 0;
    virtual void read(Texture& texture, ImageBuffer& image) = 0;

  protected:
    // The channels of the texture of an image: images with 3 channels are stored in RGBA textures
    static int getTextureC(const ImageBuffer& image);

    // Copies the image to or from tightly packed texels with the specified row pitch. Channels missing
    // from the image are set to the values typed loads return for missing channels.
    static void packTexels(const ImageBuffer& image, char* texels, size_t rowPitch);
    static void unpackTexels(const char* texels, size_t rowPitch, ImageBuffer& image);
  };

  // Creates the texture context of a D3D12, Vulkan or SYCL device
  std::unique_ptr<TextureContext> newTextureContext(DeviceType deviceType);

OIDN_NAMESPACE_END
