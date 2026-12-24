// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/image_accessor.h"
#include "core/texture.h"
#include <level_zero/ze_api.h>
#include <optional>

OIDN_NAMESPACE_BEGIN

  class SYCLEngine;

  // Texture imported from external memory into a Level Zero image, which kernels access through legacy
  // SYCL image accessors
  class SYCLTexture final : public Texture
  {
  public:
    SYCLTexture(SYCLEngine* engine, ExternalMemoryTypeFlags handleType, void* handle, const void* name,
                TextureFormat format, size_t W, size_t H, int C);
    ~SYCLTexture();

    // Distinct imports of the same resource are not detected
    bool isSameResource(const Texture& other) const override { return &other == this; }

    // Returns the image accessor of a command group
    template<ImageAccess access>
    typename TextureAccessor<access>::Surface getSurface(sycl::handler& cgh) const
    {
      sycl::image<2> sharedImage = *image;
      return sharedImage.get_access<sycl::float4, access == ImageAccess::Read ? sycl::access::mode::read
                                                                             : sycl::access::mode::write>(cgh);
    }

  private:
    ze_image_handle_t zeImage = nullptr;
    std::optional<sycl::image<2>> image; // destroyed before the Level Zero image
  };

  // Textures bound to a kernel in binding order: the read textures, then the written ones.
  // The textures of images that are not set are null.
  struct SYCLKernelTextureBinding
  {
    static constexpr int maxCount = 8;

    const Texture* textures[maxCount];
    int readCount  = 0;
    int writeCount = 0;

    template<typename Kernel>
    explicit SYCLKernelTextureBinding(const Kernel& kernel)
    {
      using Textures = KernelTextures<Kernel>;
      static_assert(Textures::readCount + Textures::writeCount <= maxCount, "too many kernel textures");
      readCount  = Textures::readCount;
      writeCount = Textures::writeCount;
      Textures::forEach(kernel, [&](const auto& image, auto slot)
      {
        if constexpr (std::is_same_v<std::remove_cv_t<std::remove_reference_t<decltype(image)>>,
                                     TextureAccessor<ImageAccess::Read>>)
          textures[slot] = image.texture;
        else
          textures[Textures::readCount + slot] = image.texture;
      });
    }
  };

  // Image accessors bound to the texture images of a kernel with the same access, in slot order
  template<ImageAccess access, int count>
  struct SYCLTextureSurfaces
  {
    typename TextureAccessor<access>::Surface surfaces[count];
  };

  template<ImageAccess access>
  struct SYCLTextureSurfaces<access, 0> {};

  // Kernel entry point of the SYCL ESIMD kernels with texture images, which are bound at entry to
  // the image accessors captured with the kernel arguments
  template<int N, typename Kernel>
  struct SYCLTextureKernelEntry
  {
    using Textures = KernelTextures<Kernel>;

    Kernel kernel;
    SYCLTextureSurfaces<ImageAccess::Read, Textures::readCount> readSurfaces;
    SYCLTextureSurfaces<ImageAccess::Write, Textures::writeCount> writeSurfaces;

    SYCLTextureKernelEntry(const Kernel& kernel, sycl::handler& cgh)
      : SYCLTextureKernelEntry(kernel, cgh, SYCLKernelTextureBinding(kernel)) {}

    oidn_inline void operator ()(sycl::nd_item<N> it) const SYCL_ESIMD_KERNEL
    {
      Kernel boundKernel = kernel;
      Textures::forEach(boundKernel, [&](auto& image, auto slot) { bindSurface(image, slot); });
      boundKernel(it);
    }

  private:
    SYCLTextureKernelEntry(const Kernel& kernel, sycl::handler& cgh, const SYCLKernelTextureBinding& binding)
      : kernel(kernel),
        readSurfaces(getSurfaces<ImageAccess::Read, Textures::readCount>(
          cgh, binding, 0, std::make_integer_sequence<int, Textures::readCount>())),
        writeSurfaces(getSurfaces<ImageAccess::Write, Textures::writeCount>(
          cgh, binding, Textures::readCount, std::make_integer_sequence<int, Textures::writeCount>())) {}

    // Image accessors are not default constructible on the host, so they are initialized in place
    template<ImageAccess access, int count, int... i>
    static SYCLTextureSurfaces<access, count> getSurfaces(sycl::handler& cgh,
                                                          const SYCLKernelTextureBinding& binding,
                                                          int first, std::integer_sequence<int, i...>)
    {
      if constexpr (count == 0)
        return {};
      else
        return {{getTexture(binding, first + i)->template getSurface<access>(cgh)...}};
    }

    // Images that are not set are never accessed, but their accessors must be valid, so they are
    // bound to the first set read texture
    static const SYCLTexture* getTexture(const SYCLKernelTextureBinding& binding, int i)
    {
      const Texture* texture = binding.textures[i];
      for (int j = 0; j < binding.readCount && !texture && i < binding.readCount; ++j)
        texture = binding.textures[j];
      if (!texture)
        throw std::logic_error("unset texture image of a SYCL kernel cannot be bound");
      return static_cast<const SYCLTexture*>(texture);
    }

    // Points a texture image of the kernel to its image accessor
    template<ImageAccess access, int slot>
    oidn_inline void bindSurface(TextureAccessor<access>& image, std::integral_constant<int, slot>) const
    {
      if constexpr (access == ImageAccess::Read)
        image.surface = &readSurfaces.surfaces[slot];
      else
        image.surface = &writeSurfaces.surfaces[slot];
    }
  };

OIDN_NAMESPACE_END
