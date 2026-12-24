// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "vec.h"
#if !defined(OIDN_COMPILE_METAL_DEVICE)
  #include <tuple>
#endif

// ISPC forward declarations
namespace ispc
{
  struct ImageAccessor;
}

OIDN_NAMESPACE_BEGIN

  struct ImageAccessor
  {
    oidn_global char* ptr;
    size_t hByteStride;  // row stride in number of bytes
    size_t wByteStride;  // pixel stride in number of bytes
    DataType dataType;   // data type
    bool blockAligned;   // whether adjacent pixels are block loadable/storable
    int C, H, W;         // channels (1-4), height, width

    // Address alignment of the block loads/stores and of the gathers of whole 8-byte pixels as
    // dwords. An image is blockAligned only if its pixels are contiguous and its rows are aligned to
    // it; blocks start at even columns, so that holds for 2-byte pixels as well.
    static constexpr size_t blockByteAlignment = 4;

    oidn_host_device_inline explicit operator bool() const { return ptr != nullptr; }

    oidn_host_device_inline size_t getByteOffset(int h, int w) const
    {
      return size_t(h) * hByteStride + size_t(w) * wByteStride;
    }

  #if defined(OIDN_COMPILE_SYCL)
    template<int BW>
    oidn_inline simd<uint32_t, BW> getByteOffset(int h, simd<int, BW> w) const
    {
      return uint32_t(h) * uint32_t(hByteStride) + simd<uint32_t, BW>(w) * uint32_t(wByteStride);
    }
  #endif

    template<typename T = float>
    oidn_host_device_inline vec3<T> get3(int h, int w) const
    {
      const oidn_global void* pixelPtr = ptr + getByteOffset(h, w);
      if (dataType == DataType::Float32)
      {
        const oidn_global float* pixel = static_cast<const oidn_global float*>(pixelPtr);
        // The network always consumes exactly 3 channels: a 4th channel is dropped, while a
        // missing one is filled by replicating the last real channel.
        if (C >= 3)
          return vec3<T>(pixel[0], pixel[1], pixel[2]);
        else if (C == 2)
          return vec3<T>(pixel[0], pixel[1], pixel[1]);
        else // if (C == 1)
          return vec3<T>(pixel[0], pixel[0], pixel[0]);
      }
      else // if (dataType == DataType::Float16)
      {
        const oidn_global half* pixel = static_cast<const oidn_global half*>(pixelPtr);
        if (C >= 3)
          return vec3<T>(pixel[0], pixel[1], pixel[2]);
        else if (C == 2)
          return vec3<T>(pixel[0], pixel[1], pixel[1]);
        else // if (C == 1)
          return vec3<T>(pixel[0], pixel[0], pixel[0]);
      }
    }

    template<typename T>
    oidn_host_device_inline void set3(int h, int w, vec3<T> value) const
    {
      oidn_global void* pixelPtr = ptr + getByteOffset(h, w);
      // Stores as many of the 3 channels as the image has; a 4th channel is left unchanged
      if (dataType == DataType::Float32)
      {
        oidn_global float* pixel = static_cast<oidn_global float*>(pixelPtr);
        if (C >= 3)
        {
          pixel[0] = value.x;
          pixel[1] = value.y;
          pixel[2] = value.z;
        }
        else if (C == 2)
        {
          pixel[0] = value.x;
          pixel[1] = value.y;
        }
        else // if (C == 1)
          pixel[0] = value.x;
      }
      else // if (dataType == DataType::Float16)
      {
        oidn_global half* pixel = static_cast<oidn_global half*>(pixelPtr);
        if (C >= 3)
        {
          pixel[0] = value.x;
          pixel[1] = value.y;
          pixel[2] = value.z;
        }
        else if (C == 2)
        {
          pixel[0] = value.x;
          pixel[1] = value.y;
        }
        else // if (C == 1)
          pixel[0] = value.x;
      }
    }

  #if defined(OIDN_COMPILE_SYCL)
    // Loads the first channel of a pixel
    oidn_inline float load1(int h, int w) const
    {
      return gather<1>(h, simd<int, 1>(w), simd_mask<1>(1))[0][0];
    }

    // Loads C channels of the BW adjacent pixels at columns w, which must be contiguous: with a block
    // load if the pixels are block aligned and all in bounds, otherwise with a gather. C is the
    // image's channel count, or 3 of a 4-channel image.
    template<int C, int BW>
    oidn_inline vec_simd<C, float, BW> load(int h, simd<int, BW> w, simd_mask<BW> mask) const
    {
      static_assert(C >= 1 && C <= 4, "images have 1 to 4 channels");
      const simd<uint32_t, BW> offset = getByteOffset(h, w);
      if (dataType == DataType::Float32)
        return load<float, C>(offset, mask);
      else
        return load<half, C>(offset, mask);
    }

    // Gathers C channels of BW pixels at arbitrary columns w (C as for load)
    template<int C, int BW>
    oidn_inline vec_simd<C, float, BW> gather(int h, simd<int, BW> w, simd_mask<BW> mask) const
    {
      static_assert(C >= 1 && C <= 4, "images have 1 to 4 channels");
      const simd<uint32_t, BW> offset = getByteOffset(h, w);
      if (dataType == DataType::Float32)
        return gather<float, C>(offset, mask);
      else
        return gather<half, C>(offset, mask);
    }

    // Stores the C channels (the image's channel count) of the BW adjacent pixels at columns w, which
    // must be contiguous: with a block store if the pixels are block aligned and all in bounds,
    // otherwise with a scatter
    template<int C, typename T, int BW>
    oidn_inline void store(int h, simd<int, BW> w, const vec_simd<C, T, BW>& value,
                           simd_mask<BW> mask) const
    {
      static_assert(C >= 1 && C <= 4, "images have 1 to 4 channels");
      const simd<uint32_t, BW> offset = getByteOffset(h, w);
      if (dataType == DataType::Float32)
        store<float>(offset, value, mask);
      else
        store<half>(offset, value, mask);
    }

    // Loads the 3 channels the network consumes from the image, which has C channels: a missing channel
    // replicates the last real one, a 4th channel is not loaded. Like load, w must be contiguous.
    template<int BW>
    oidn_inline vec_simd<3, float, BW> load3(int h, simd<int, BW> w, simd_mask<BW> mask) const
    {
      const simd<uint32_t, BW> offset = getByteOffset(h, w);
      if (dataType == DataType::Float32)
        return load3<float>(offset, mask);
      else
        return load3<half>(offset, mask);
    }

    // Gathers the 3 channels the network consumes (see load3) from pixels at arbitrary columns w
    template<int BW>
    oidn_inline vec_simd<3, float, BW> gather3(int h, simd<int, BW> w, simd_mask<BW> mask) const
    {
      const simd<uint32_t, BW> offset = getByteOffset(h, w);
      if (dataType == DataType::Float32)
        return gather3<float>(offset, mask);
      else
        return gather3<half>(offset, mask);
    }

  private:
    // The operations above for the storage type DataT of the image, given the byte offsets of the pixels

    // Block-aligned pixels are C elements wide, except 3-channel pixels, which are padded to 4
    template<int C>
    static constexpr int blockPixelSize = (C == 3) ? 4 : C;

    template<typename DataT, int C, int BW>
    oidn_inline vec_simd<C, float, BW> loadBlock(uint32_t offset) const
    {
      constexpr int P = blockPixelSize<C>;
      const DataT* base = reinterpret_cast<const DataT*>(ptr + offset);
      simd<DataT, BW * P> data = lsc_block_load<DataT, BW * P>(base, overaligned<blockByteAlignment>);
      vec_simd<C, float, BW> value;
      #pragma unroll
      for (int c = 0; c < C; ++c)
        value[c] = data.template select<BW, P>(c);
      return value;
    }

    template<typename DataT, int C, int BW>
    oidn_inline vec_simd<C, float, BW> load(simd<uint32_t, BW> offset, simd_mask<BW> mask) const
    {
      // Pixels that cannot be block loaded are at the border of an image, or not block aligned at all:
      // channel gathers handle both (the pixel gather would not pay off for the border)
      if (blockAligned && mask.all())
        return loadBlock<DataT, C, BW>(offset[0]);
      else
        return gatherChannels<DataT, C>(offset, mask);
    }

    template<typename DataT, int C, int BW>
    oidn_inline vec_simd<C, float, BW> gather(simd<uint32_t, BW> offset, simd_mask<BW> mask) const
    {
      if constexpr (std::is_same_v<DataT, half> && C >= 2)
      {
        if (blockAligned)
          return gatherHalfPixels<C>(offset, mask);
      }
      return gatherChannels<DataT, C>(offset, mask);
    }

    // Gathers with one message per pixel for floats, but one per channel for halves, which cannot be
    // gathered as vectors (d16u32)
    template<typename DataT, int C, int BW>
    oidn_inline vec_simd<C, float, BW> gatherChannels(simd<uint32_t, BW> offset, simd_mask<BW> mask) const
    {
      vec_simd<C, float, BW> value;
      if constexpr (std::is_same_v<DataT, float>)
      {
        simd<float, BW * C> data = lsc_gather<float, C>(reinterpret_cast<const float*>(ptr), offset, mask);
        #pragma unroll
        for (int c = 0; c < C; ++c)
          value[c] = data.template select<BW, 1>(c * BW);
      }
      else
      {
        #pragma unroll
        for (int c = 0; c < C; ++c)
          value[c] = gatherHalfChannel(offset, c, mask);
      }
      return value;
    }

    // The first C (2-4) channels of a block-aligned half pixel are 1 or 2 dwords, which one dword
    // gather reads whole
    template<int C, int BW>
    oidn_inline vec_simd<C, float, BW> gatherHalfPixels(simd<uint32_t, BW> offset, simd_mask<BW> mask) const
    {
      constexpr int dwordN = (C + 1) / 2;
      const uint32_t* base = reinterpret_cast<const uint32_t*>(ptr);
      simd<uint32_t, BW * dwordN> data = lsc_gather<uint32_t, dwordN>(base, offset, mask);
      auto halves = data.template bit_cast_view<half>();
      vec_simd<C, float, BW> value;
      #pragma unroll
      for (int c = 0; c < C; ++c)
        value[c] = halves.template select<BW, 2>((c / 2) * 2 * BW + (c % 2));
      return value;
    }

    // Gathers channel c of the pixels
    template<int BW>
    oidn_inline simd<half, BW> gatherHalfChannel(simd<uint32_t, BW> offset, int c, simd_mask<BW> mask) const
    {
      return lsc_gather<half>(reinterpret_cast<const half*>(ptr), offset + uint32_t(c * sizeof(half)), mask);
    }

    template<typename DataT, int C, typename T, int BW>
    oidn_inline void store(simd<uint32_t, BW> offset, const vec_simd<C, T, BW>& value,
                           simd_mask<BW> mask) const
    {
      if (blockAligned && mask.all())
      {
        constexpr int P = blockPixelSize<C>;
        simd<DataT, BW * P> data;
        #pragma unroll
        for (int c = 0; c < C; ++c)
          data.template select<BW, P>(c) = simd<DataT, BW>(value[c]);
        if constexpr (P > C)
          data.template select<BW, P>(C) = DataT(0); // padding
        DataT* base = reinterpret_cast<DataT*>(ptr + offset[0]);
        lsc_block_store<DataT, BW * P>(base, data, overaligned<blockByteAlignment>);
      }
      else if constexpr (std::is_same_v<DataT, float>)
      {
        // One message scatters every channel of a pixel
        simd<float, BW * C> data;
        #pragma unroll
        for (int c = 0; c < C; ++c)
          data.template select<BW, 1>(c * BW) = simd<float, BW>(value[c]);
        lsc_scatter<float, C>(reinterpret_cast<float*>(ptr), offset, data, mask);
      }
      else
      {
        // Halves cannot be scattered as vectors (d16u32): one message per channel
        #pragma unroll
        for (int c = 0; c < C; ++c)
          lsc_scatter<half>(reinterpret_cast<half*>(ptr), offset + uint32_t(c * sizeof(half)),
                            simd<half, BW>(value[c]), mask);
      }
    }

    // The 3 channels the network consumes from the first loadC channels of the image (see load3)
    template<int loadC, int BW>
    static oidn_inline vec_simd<3, float, BW> toChannels3(const vec_simd<loadC, float, BW>& value)
    {
      return vec_simd<3, float, BW>(value[0], value[(loadC > 1) ? 1 : 0], value[loadC - 1]);
    }

    template<typename DataT, int BW>
    oidn_inline vec_simd<3, float, BW> load3(simd<uint32_t, BW> offset, simd_mask<BW> mask) const
    {
      if (blockAligned && mask.all())
      {
        if (C >= 3)
          return toChannels3(loadBlock<DataT, 3, BW>(offset[0]));
        else if (C == 2)
          return toChannels3(loadBlock<DataT, 2, BW>(offset[0]));
        else
          return toChannels3(loadBlock<DataT, 1, BW>(offset[0]));
      }
      return gather3Channels<DataT>(offset, mask);
    }

    template<typename DataT, int BW>
    oidn_inline vec_simd<3, float, BW> gather3(simd<uint32_t, BW> offset, simd_mask<BW> mask) const
    {
      if constexpr (std::is_same_v<DataT, half>)
      {
        if (blockAligned && C >= 3)
          return toChannels3(gatherHalfPixels<3>(offset, mask));
      }
      return gather3Channels<DataT>(offset, mask);
    }

    template<typename DataT, int BW>
    oidn_inline vec_simd<3, float, BW> gather3Channels(simd<uint32_t, BW> offset, simd_mask<BW> mask) const
    {
      if constexpr (std::is_same_v<DataT, float>)
      {
        if (C >= 3)
          return toChannels3(gatherChannels<float, 3>(offset, mask));
        else if (C == 2)
          return toChannels3(gatherChannels<float, 2>(offset, mask));
        else
          return toChannels3(gatherChannels<float, 1>(offset, mask));
      }
      else
      {
        vec_simd<3, float, BW> value;
        value.x = gatherHalfChannel(offset, 0, mask);
        if (C >= 2)
        {
          value.y = gatherHalfChannel(offset, 1, mask);
          if (C >= 3)
            value.z = gatherHalfChannel(offset, 2, mask);
          else
            value.z = value.y;
        }
        else
          value.y = value.z = value.x;
        return value;
      }
    }
  #endif
  };

#if !defined(OIDN_COMPILE_METAL_DEVICE)
  // Storage of the images accessed by a kernel
  enum class ImageStorage
  {
    Buffer,
    Texture,
  };

  enum class ImageAccess
  {
    Read,
    Write,
  };

  class Texture;

  // Image stored in a texture, accessed with typed loads and stores that convert between the texture
  // format and float (dataport messages on Xe-HPG, LSC messages on Xe2+). The image may be a region
  // of the texture. Kernels list their image members in an `images` tuple of member pointers, by
  // which the kernel entry binds the surface of each texture.
  template<ImageAccess access>
  struct TextureAccessor
  {
    const Texture* texture = nullptr; // host only, null if the image is not set
    const void* surface = nullptr;    // device only, bound at kernel entry
    int C = 0, H = 0, W = 0;          // channels (1-4, 0 if not set), height, width
    int hBegin = 0, wBegin = 0;       // position of the image in the texture

    oidn_inline explicit operator bool() const { return C > 0; }

  #if defined(OIDN_COMPILE_SYCL)
    // Typed messages require a legacy image accessor
  #pragma clang diagnostic push
  #pragma clang diagnostic ignored "-Wdeprecated-declarations"
    using Surface = sycl::accessor<sycl::float4, 2,
                                   access == ImageAccess::Read ? sycl::access::mode::read
                                                               : sycl::access::mode::write,
                                   sycl::access::target::image>;
  #pragma clang diagnostic pop
  #endif

  #if defined(OIDN_COMPILE_SYCL) && defined(OIDN_TEXTURE)
    // Loads the first channel of a pixel
    oidn_inline float load1(int h, int w) const
    {
      constexpr int BW = 8; // the smallest width of typed loads
      return gather<1>(h, simd<int, BW>(w), simd_mask<BW>(1))[0][0];
    }

    // Typed loads address each pixel, so contiguous and arbitrary columns are loaded the same way
    template<int BW>
    oidn_inline vec_simd<3, float, BW> load3(int h, simd<int, BW> w, simd_mask<BW> mask) const
    {
      return gather3(h, w, mask);
    }

    // Loads 3 channels with one message for every image, then replicates the last channel of images
    // with fewer channels
    template<int BW>
    oidn_inline vec_simd<3, float, BW> gather3(int h, simd<int, BW> w, simd_mask<BW> mask) const
    {
      vec_simd<3, float, BW> c = gather<3>(h, w, mask);
      c.y.merge(c.x, simd_mask<BW>(C < 2));
      c.z.merge(c.y, simd_mask<BW>(C < 3));
      return c;
    }

    // Loads the first C channels of the pixels
    template<int C, int BW>
    oidn_inline vec_simd<C, float, BW> load(int h, simd<int, BW> w, simd_mask<BW> mask) const
    {
      return gather<C>(h, w, mask);
    }

    template<int C, int BW>
    oidn_inline vec_simd<C, float, BW> gather(int h, simd<int, BW> w, simd_mask<BW> mask) const
    {
      static_assert(C >= 1 && C <= 4, "an image load supports 1 to 4 channels");
      simd<float, BW * C> data = gatherTyped<BW, C>(h, w, mask);
      vec_simd<C, float, BW> value;
      #pragma unroll
      for (int c = 0; c < C; ++c)
        value[c] = data.template select<BW, 1>(c * BW);
      return value;
    }

    // Stores C channels and sets the other channels of the texture to 0, except alpha to 1;
    // the conversion to the texture format rounds as the graphics API defines (toward zero in D3D12)
    template<int C, typename T, int BW>
    oidn_inline void store(int h, simd<int, BW> w, const vec_simd<C, T, BW>& value,
                           simd_mask<BW> mask) const
    {
      static_assert(access == ImageAccess::Write, "the texture is not writable");
      static_assert(C >= 1 && C <= 4, "an image store supports 1 to 4 channels");
      simd<float, BW * 4> data;
      #pragma unroll
      for (int c = 0; c < C; ++c)
        data.template select<BW, 1>(c * BW) = simd<float, BW>(value[c]);
      #pragma unroll
      for (int c = C; c < 4; ++c)
        data.template select<BW, 1>(c * BW) = (c == 3) ? 1.f : 0.f;
    #if defined(OIDN_ARCH_XEHPG)
      esimdx::scatter_rgba_typed<float, BW>(getSurface(), simd<uint32_t, BW>(w + wBegin),
                                            simd<uint32_t, BW>(h + hBegin), 0, data, mask);
    #else
      esimdx::lsc_scatter_rgba_typed<float, BW>(getSurface(), simd<uint32_t, BW>(w + wBegin),
                                                simd<uint32_t, BW>(h + hBegin), 0, 0, data, mask);
    #endif
    }

  private:
    oidn_inline const Surface& getSurface() const
    {
      return *static_cast<const Surface*>(surface);
    }

    // Gathers the first loadC channels with typed loads
    template<int BW, int loadC>
    oidn_inline simd<float, BW * loadC> gatherTyped(int h, simd<int, BW> w, simd_mask<BW> mask) const
    {
      static_assert(access == ImageAccess::Read, "the texture is not readable");
      constexpr rgba_channel_mask channelMask = (loadC == 1) ? rgba_channel_mask::R
                                              : (loadC == 2) ? rgba_channel_mask::GR
                                              : (loadC == 3) ? rgba_channel_mask::BGR
                                                             : rgba_channel_mask::ABGR;
    #if defined(OIDN_ARCH_XEHPG)
      return esimdx::gather_rgba_typed<float, BW, channelMask>(
        getSurface(), simd<uint32_t, BW>(w + wBegin), simd<uint32_t, BW>(h + hBegin), 0, mask);
    #else
      return esimdx::lsc_gather_rgba_typed<float, BW, channelMask>(
        getSurface(), simd<uint32_t, BW>(w + wBegin), simd<uint32_t, BW>(h + hBegin), 0, 0, mask);
    #endif
    }
  #endif
  };

  // Accessors of the images read and written by a kernel
  template<ImageStorage storage>
  using ReadImageAccessor = std::conditional_t<storage == ImageStorage::Buffer,
                                               ImageAccessor, TextureAccessor<ImageAccess::Read>>;
  template<ImageStorage storage>
  using WriteImageAccessor = std::conditional_t<storage == ImageStorage::Buffer,
                                                ImageAccessor, TextureAccessor<ImageAccess::Write>>;

  // Texture images of a kernel, listed by its `images` tuple of member pointers, if any
  template<typename Kernel, typename = void>
  struct KernelTextures
  {
    static constexpr int readCount  = 0;
    static constexpr int writeCount = 0;

    template<typename KernelT, typename F>
    static oidn_inline void forEach(KernelT&, F&&) {}
  };

  template<typename Kernel>
  struct KernelTextures<Kernel, std::void_t<decltype(Kernel::images)>>
  {
  private:
    using Members = std::remove_const_t<decltype(Kernel::images)>;
    static constexpr int memberCount = int(std::tuple_size_v<Members>);

    template<int i>
    using Image = std::remove_reference_t<decltype(std::declval<Kernel&>().*std::get<i>(Kernel::images))>;

    template<ImageAccess access, int i = 0>
    static constexpr int count()
    {
      if constexpr (i == memberCount)
        return 0;
      else
        return int(std::is_same_v<Image<i>, TextureAccessor<access>>) + count<access, i + 1>();
    }

    template<int i, int readSlot, int writeSlot, typename KernelT, typename F>
    static oidn_inline void forEachFrom(KernelT& kernel, F& f)
    {
      if constexpr (i < memberCount)
      {
        auto& image = kernel.*std::get<i>(Kernel::images);
        if constexpr (std::is_same_v<Image<i>, TextureAccessor<ImageAccess::Read>>)
        {
          f(image, std::integral_constant<int, readSlot>());
          forEachFrom<i + 1, readSlot + 1, writeSlot>(kernel, f);
        }
        else if constexpr (std::is_same_v<Image<i>, TextureAccessor<ImageAccess::Write>>)
        {
          f(image, std::integral_constant<int, writeSlot>());
          forEachFrom<i + 1, readSlot, writeSlot + 1>(kernel, f);
        }
        else
          forEachFrom<i + 1, readSlot, writeSlot>(kernel, f);
      }
    }

  public:
    static constexpr int readCount  = count<ImageAccess::Read>();
    static constexpr int writeCount = count<ImageAccess::Write>();

    // Calls f(texture accessor, slot) for each texture image, where the slot is the compile-time
    // index of the texture among those with the same access
    template<typename KernelT, typename F>
    static oidn_inline void forEach(KernelT& kernel, F&& f)
    {
      forEachFrom<0, 0, 0>(kernel, f);
    }
  };
#endif

OIDN_NAMESPACE_END