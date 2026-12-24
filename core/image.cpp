// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "image.h"
#include "engine.h"

OIDN_NAMESPACE_BEGIN

  namespace
  {
    // Kernels read and write the channels of textures as floats
    Format getTextureFormat(int C)
    {
      switch (C)
      {
      case 1: return Format::Float;
      case 2: return Format::Float2;
      case 3: return Format::Float3;
      case 4: return Format::Float4;
      default:
        throw std::logic_error("invalid number of texture channels");
      }
    }

    // Returns the size of a region of a texture in a dimension of the specified size, where a region
    // size of 0 extends the region to the end of the texture
    size_t getTextureRegionSize(size_t begin, size_t size, size_t textureSize)
    {
      if (begin >= textureSize || size > textureSize - begin)
        throw Exception(Error::InvalidArgument, "texture region is out of bounds");
      return size != 0 ? size : textureSize - begin;
    }
  }

  ImageDesc::ImageDesc(Format format, size_t width, size_t height, size_t pixelByteStride, size_t rowByteStride)
    : width(width),
      height(height),
      format(format),
      byteSize(0)
  {
    const size_t C = size_t(getC());
    if (width > maxDim || height > maxDim || !isMulSafe(width, height))
      throw Exception(Error::InvalidArgument, "image size is too large");

    const size_t numPixels = width * height;
    if (!isMulSafe(numPixels, C) ||
        numPixels * C > std::numeric_limits<int>::max())
      throw Exception(Error::InvalidArgument, "image size is too large");

    const size_t pixelByteSize = getFormatSize(format);
    if (pixelByteStride != 0)
    {
      if (pixelByteStride < pixelByteSize)
        throw Exception(Error::InvalidArgument, "pixel stride is smaller than pixel size");
      wByteStride = pixelByteStride;
    }
    else
      wByteStride = pixelByteSize;

    if (!isMulSafe(width, wByteStride))
      throw Exception(Error::InvalidArgument, "image strides are too large");
    const size_t minRowByteStride = width * wByteStride;

    if (rowByteStride != 0)
    {
      if (rowByteStride < minRowByteStride)
        throw Exception(Error::InvalidArgument, "row stride is smaller than width * pixel stride");
      hByteStride = rowByteStride;
    }
    else
      hByteStride = minRowByteStride;

    // The strides must keep every element aligned to its size (the start of the data is checked by
    // Image::checkAlignment)
    if (format != Format::Undefined)
    {
      const size_t elemByteSize = getDataTypeSize(getDataType());
      if (wByteStride % elemByteSize != 0)
        throw Exception(Error::InvalidArgument, "pixel stride is not a multiple of the element size");
      if (hByteStride % elemByteSize != 0)
        throw Exception(Error::InvalidArgument, "row stride is not a multiple of the element size");
    }

    if (width == 0 || height == 0)
      return;

    if (!isMulSafe(height - 1, hByteStride) ||
        !isMulSafe(width - 1, wByteStride))
      throw Exception(Error::InvalidArgument, "image strides are too large");

    const size_t lastRowByteOffset = (height - 1) * hByteStride;
    const size_t lastPixelByteOffset = (width - 1) * wByteStride;
    if (!isAddSafe(lastRowByteOffset, lastPixelByteOffset))
      throw Exception(Error::InvalidArgument, "image strides are too large");

    const size_t lastByteOffset = lastRowByteOffset + lastPixelByteOffset;
    if (!isAddSafe(lastByteOffset, pixelByteSize))
      throw Exception(Error::InvalidArgument, "image strides are too large");

    byteSize = lastByteOffset + pixelByteSize;
  }

  Image::Image() :
    ImageDesc(Format::Undefined, 0, 0),
    ptr(nullptr) {}

  Image::Image(void* ptr, Format format, size_t width, size_t height, size_t byteOffset, size_t pixelByteStride, size_t rowByteStride)
    : ImageDesc(format, width, height, pixelByteStride, rowByteStride)
  {
    checkByteSize();

    if (ptr == nullptr && (byteOffset > 0 || getByteSize() > 0))
      throw Exception(Error::InvalidArgument, "image pointer is null");

    // The size of the memory region is unknown, so the image cannot be bounds checked against it,
    // but the address of the last byte of the image must be still representable, otherwise the
    // pointer arithmetic below would overflow
    const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
    if (!isAddSafe(address, byteOffset) ||
        !isAddSafe(address + byteOffset, getByteSize()))
      throw Exception(Error::InvalidArgument, "image region is out of range");

    this->ptr = static_cast<char*>(ptr) + byteOffset;
    checkAlignment(byteOffset);
  }

  Image::Image(const Ref<Buffer>& buffer, const ImageDesc& desc, size_t byteOffset)
    : Memory(buffer, byteOffset),
      ImageDesc(desc)
  {
    checkByteSize();

    if (!isRangeValid(byteOffset, getByteSize(), buffer->getByteSize()))
      throw Exception(Error::InvalidArgument, "buffer range is out of bounds");

    this->ptr = static_cast<char*>(buffer->getPtr()) + byteOffset;
    checkAlignment(byteOffset);
  }

  Image::Image(const Ref<Buffer>& buffer, Format format, size_t width, size_t height, size_t byteOffset, size_t pixelByteStride, size_t rowByteStride)
    : Memory(buffer, byteOffset),
      ImageDesc(format, width, height, pixelByteStride, rowByteStride)
  {
    checkByteSize();

    if (!isRangeValid(byteOffset, getByteSize(), buffer->getByteSize()))
      throw Exception(Error::InvalidArgument, "buffer range is out of bounds");

    this->ptr = static_cast<char*>(buffer->getPtr()) + byteOffset;
    checkAlignment(byteOffset);
  }

  Image::Image(Engine* engine, Format format, size_t width, size_t height)
    : Memory(engine->newBuffer(width * height * getFormatSize(format), Storage::Device)),
      ImageDesc(format, width, height)
  {
    checkByteSize();

    this->ptr = static_cast<char*>(buffer->getPtr());
  }

  void Image::checkByteSize() const
  {
    if (getByteSize() > UINT32_MAX)
      throw Exception(Error::InvalidArgument, "image data is larger than 4 GB");
  }

  void Image::checkAlignment(size_t byteOffset) const
  {
    if (format == Format::Undefined)
      return;

    const size_t elemByteSize = getDataTypeSize(getDataType());
    if (byteOffset % elemByteSize != 0)
      throw Exception(Error::InvalidArgument, "image byte offset is not a multiple of the element size");
    if (reinterpret_cast<uintptr_t>(ptr) % elemByteSize != 0)
      throw Exception(Error::InvalidArgument, "image data is not aligned to the element size");
  }

  Image::Image(const Ref<Texture>& texture, size_t wBegin, size_t hBegin, size_t width, size_t height)
    : ImageDesc(getTextureFormat(texture->getC()),
                getTextureRegionSize(wBegin, width,  size_t(texture->getW())),
                getTextureRegionSize(hBegin, height, size_t(texture->getH()))),
      ptr(nullptr),
      texture(texture),
      hBegin(int(hBegin)),
      wBegin(int(wBegin)) {}

  void Image::postRealloc()
  {
    if (buffer)
    {
      // The buffer is null if reallocating its heap has failed, in which case the image must
      // become null as well instead of pointing to a bogus address
      char* bufferPtr = static_cast<char*>(buffer->getPtr());
      ptr = bufferPtr ? bufferPtr + byteOffset : nullptr;
    }
  }

  bool Image::overlaps(const Image& other) const
  {
    if (!*this || !other)
      return false;

    // Textures are views of graphics API resources, which may alias each other's memory
    if (texture || other.texture)
      return true;

    // If any of the images are not backed by non-shared buffers, we cannot determine whether they
    // overlap due to potential virtual address aliasing, so we conservatively assume they do
    if (!buffer || buffer->isShared() || !other.buffer || other.buffer->isShared())
      return true;

    // If the images are backed by different non-shared buffers, they cannot overlap
    if (buffer != other.buffer)
      return false;

    // Check whether the memory ranges inside the same buffer overlap
    const char* begin1 = ptr;
    const char* end1   = ptr + getByteSize();
    const char* begin2 = other.ptr;
    const char* end2   = other.ptr + other.getByteSize();

    return begin1 < end2 && begin2 < end1;
  }

OIDN_NAMESPACE_END
