// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "buffer.h"
#include "texture.h"
#include "image_accessor.h"
#include "exception.h"

OIDN_NAMESPACE_BEGIN

  class Engine;

  struct ImageDesc
  {
    static constexpr size_t maxDim = 65536;

    size_t width       = 0;                  // width in number of pixels
    size_t height      = 0;                  // height in number of pixels
    size_t wByteStride = 0;                  // pixel stride in number of bytes
    size_t hByteStride = 0;                  // row stride in number of bytes
    Format format      = Format::Undefined;  // pixel format
    size_t byteSize    = 0;                  // total size in bytes

    ImageDesc() = default;
    ImageDesc(Format format, size_t width, size_t height, size_t pixelByteStride = 0, size_t rowByteStride = 0);

    // Returns the number of channels
    oidn_inline int getC() const
    {
      switch (format)
      {
      case Format::Undefined:
        return 0;
      case Format::Float:
      case Format::Half:
        return 1;
      case Format::Float2:
      case Format::Half2:
        return 2;
      case Format::Float3:
      case Format::Float3Aligned:
      case Format::Half3:
      case Format::Half3Aligned:
        return 3;
      case Format::Float4:
      case Format::Half4:
        return 4;
      default:
        throw Exception(Error::InvalidArgument, "invalid image format");
      }
    }

    // Returns the height of the image
    oidn_inline int getH() const { return int(height); }

    // Returns the width of the image
    oidn_inline int getW() const { return int(width); }

    // Returns the number of pixels in the image
    oidn_inline size_t getNumElements() const { return width * height; }

    // Returns the size in bytes of the image
    oidn_inline size_t getByteSize() const
    {
      return byteSize;
    }

    oidn_inline DataType getDataType() const
    {
      return getFormatDataType(format);
    }
  };

  class Image final : public Memory, private ImageDesc
  {
  public:
    Image();
    Image(void* ptr, Format format, size_t width, size_t height, size_t byteOffset, size_t pixelByteStride, size_t rowByteStride);
    Image(const Ref<Buffer>& buffer, const ImageDesc& desc, size_t byteOffset);
    Image(const Ref<Buffer>& buffer, Format format, size_t width, size_t height, size_t byteOffset, size_t pixelByteStride, size_t rowByteStride);
    Image(Engine* engine, Format format, size_t width, size_t height);
    // Region of a texture, which extends to the end of the texture in the dimensions where its size is 0;
    // pixels are accessed as floats
    Image(const Ref<Texture>& texture, size_t wBegin, size_t hBegin, size_t width, size_t height);

    void postRealloc() override;

    oidn_inline const ImageDesc& getDesc() const { return *this; }
    oidn_inline Format getFormat() const { return format; }

    using ImageDesc::getC;
    using ImageDesc::getH;
    using ImageDesc::getW;
    using ImageDesc::getNumElements;
    using ImageDesc::getByteSize;
    using ImageDesc::getDataType;

    oidn_inline void* getPtr() const { return ptr; }
    oidn_inline Texture* getTexture() const { return texture.get(); }
    oidn_inline bool isTexture() const { return bool(texture); }
    oidn_inline operator bool() const { return ptr || buffer || texture; }

    operator ImageAccessor()
    {
      if (texture)
        throw std::logic_error("texture image accessed as a buffer image");

      ImageAccessor acc;
      acc.ptr = ptr;
      acc.hByteStride = hByteStride;
      acc.wByteStride = wByteStride;
      acc.dataType = getDataType();
      acc.blockAligned = isPowerOfTwo(wByteStride) && wByteStride == getFormatSize(format) &&
                         reinterpret_cast<uintptr_t>(ptr) % ImageAccessor::blockByteAlignment == 0 &&
                         hByteStride % ImageAccessor::blockByteAlignment == 0;
      acc.C = getC();
      if (acc.C > 4)
        throw std::logic_error("unsupported number of channels for image accessor");
      acc.H = getH();
      acc.W = getW();
      return acc;
    }

    template<ImageAccess access>
    operator TextureAccessor<access>() const
    {
      if (!texture && *this)
        throw std::logic_error("buffer image accessed as a texture image");

      TextureAccessor<access> acc;
      acc.texture = texture.get();
      acc.surface = nullptr;
      acc.C = getC();
      acc.H = getH();
      acc.W = getW();
      acc.hBegin = hBegin;
      acc.wBegin = wBegin;
      return acc;
    }

    operator ispc::ImageAccessor();

    // Determines whether two images overlap in memory
    bool overlaps(const Image& other) const;

  private:
    // Throws if the byte offset is not a multiple of the element size, or if the data is not aligned
    // to it (its base address may be user-allocated memory)
    void checkAlignment(size_t byteOffset) const;

    // Throws if the data of the image is larger than 4 GB, as kernels address it with 32-bit byte
    // offsets (texture images are addressed by pixel coordinates instead)
    void checkByteSize() const;

    char* ptr; // pointer to the first pixel
    Ref<Texture> texture;
    int hBegin = 0, wBegin = 0; // position of the first pixel in the texture
  };

OIDN_NAMESPACE_END
