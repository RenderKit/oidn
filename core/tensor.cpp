// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "tensor.h"
#include "engine.h"
#include <fstream>

OIDN_NAMESPACE_BEGIN

  std::ostream& operator <<(std::ostream& sm, const TensorDims& dims)
  {
    sm << "[";
    for (size_t i = 0; i < dims.size(); ++i)
    {
      if (i > 0)
        sm << ", ";
      sm << dims[i];
    }
    sm << "]";
    return sm;
  }

  // -----------------------------------------------------------------------------------------------
  // Tensor
  // -----------------------------------------------------------------------------------------------

  Tensor::Tensor(const TensorDesc& desc)
    : TensorDesc(desc)
  {
    if (!desc.isValid())
      throw std::invalid_argument("invalid tensor descriptor");
  }

  Tensor::Tensor(const Ref<Buffer>& buffer, const TensorDesc& desc, size_t byteOffset)
    : Memory(buffer, byteOffset),
      TensorDesc(desc)
  {
    if (!desc.isValid())
      throw std::invalid_argument("invalid tensor descriptor");
  }

  Ref<Tensor> Tensor::toDevice(Engine* engine, Storage storage)
  {
    return this;
  }

#if defined(OIDN_DEBUG_DUMP_TENSORS)

  // Copies tensor data to host memory if necessary
  static const void* getHostPtr(const Tensor& t, std::vector<uint8_t>& hostBytes)
  {
    const auto buf = t.getBuffer();
    if (buf && buf->getStorage() == Storage::Device)
    {
      hostBytes.resize(t.getByteSize());
      buf->getEngine()->usmCopy(hostBytes.data(), t.getPtr(), t.getByteSize());
      return hostBytes.data();
    }
    return t.getPtr();
  }

  // Returns the NumPy dtype descriptor string for a given element type
  template<typename T> static const char* numpyDtype();
  template<> const char* numpyDtype<float>()    { return "<f4"; }
  template<> const char* numpyDtype<half>()     { return "<f2"; }
  template<> const char* numpyDtype<uint8_t>()  { return "|u1"; }
  template<> const char* numpyDtype<int8_t>()   { return "|i1"; }

  // Writes a raw array to a NumPy .npy file (v1.0, C order)
  static void writeNumpyFile(const std::string& filename,
                             const void* data, size_t elementSize, size_t numElements,
                             const char* dtype, int rank, const int* shape)
  {
    std::ofstream file(filename, std::ios::binary);
    if (file.fail())
      throw std::runtime_error("cannot open file: " + filename);

    // Build shape string
    std::string shapeStr = "(";
    for (int i = 0; i < rank; ++i)
    {
      if (i > 0) shapeStr += ", ";
      shapeStr += std::to_string(shape[i]);
    }
    if (rank == 1)
      shapeStr += ","; // trailing comma required for 1-tuple
    shapeStr += ")";

    // Build header dict (NumPy v1.0 format)
    std::string header = std::string("{'descr': '") + dtype + "', 'fortran_order': False, 'shape': " + shapeStr + ", }";

    // Pad header so that 10 (magic+version+len field) + HEADER_LEN is a multiple of 64
    const size_t prefixSize = 10;
    const size_t minHeaderLen = header.size() + 1; // +1 for '\n'
    const size_t headerLen = ((prefixSize + minHeaderLen + 63) / 64) * 64 - prefixSize;
    header += std::string(headerLen - minHeaderLen, ' ');
    header += '\n';

    const uint8_t magic[] = {0x93, 'N', 'U', 'M', 'P', 'Y', 0x01, 0x00};
    file.write(reinterpret_cast<const char*>(magic), sizeof(magic));
    const uint16_t hdrLen = static_cast<uint16_t>(headerLen);
    file.write(reinterpret_cast<const char*>(&hdrLen), sizeof(hdrLen));
    file.write(header.data(), header.size());
    file.write(reinterpret_cast<const char*>(data), numElements * elementSize);
  }

  uint32_t Tensor::getHash() const
  {
    std::vector<uint8_t> hostBytes;
    const auto* bytes = static_cast<const uint8_t*>(getHostPtr(*this, hostBytes));

    const size_t numBytes = getByteSize();
    uint32_t hash = 0x811c9dc5;
    for (size_t i = 0; i < numBytes; ++i)
    {
      hash ^= bytes[i];
      hash *= 0x1000193;
    }
    return hash;
  }

  void Tensor::dump(const std::string& filename) const
  {
    std::vector<uint8_t> hostBytes;
    const void* hostPtr = getHostPtr(*this, hostBytes);

    if      (dataType == DataType::Float32 && layout == TensorLayout::chw)
      dumpImpl<float, TensorLayout::chw>(hostPtr, filename);
    else if (dataType == DataType::Float32 && layout == TensorLayout::Chw8c)
      dumpImpl<float, TensorLayout::Chw8c>(hostPtr, filename);
    else if (dataType == DataType::Float32 && layout == TensorLayout::Chw16c)
      dumpImpl<float, TensorLayout::Chw16c>(hostPtr, filename);
    else if (dataType == DataType::Float32 && layout == TensorLayout::Chw32c)
      dumpImpl<float, TensorLayout::Chw32c>(hostPtr, filename);
    else if (dataType == DataType::Float32 && layout == TensorLayout::hwc)
      dumpImpl<float, TensorLayout::hwc>(hostPtr, filename);
    else if (dataType == DataType::Float16 && layout == TensorLayout::chw)
      dumpImpl<half, TensorLayout::chw>(hostPtr, filename);
    else if (dataType == DataType::Float16 && layout == TensorLayout::Chw8c)
      dumpImpl<half, TensorLayout::Chw8c>(hostPtr, filename);
    else if (dataType == DataType::Float16 && layout == TensorLayout::Chw16c)
      dumpImpl<half, TensorLayout::Chw16c>(hostPtr, filename);
    else if (dataType == DataType::Float16 && layout == TensorLayout::Chw32c)
      dumpImpl<half, TensorLayout::Chw32c>(hostPtr, filename);
    else if (dataType == DataType::Float16 && layout == TensorLayout::hwc)
      dumpImpl<half, TensorLayout::hwc>(hostPtr, filename);
    else if (dataType == DataType::UInt8 && layout == TensorLayout::chw)
      dumpImpl<uint8_t, TensorLayout::chw>(hostPtr, filename);
    else if (dataType == DataType::UInt8 && layout == TensorLayout::Chw8c)
      dumpImpl<uint8_t, TensorLayout::Chw8c>(hostPtr, filename);
    else if (dataType == DataType::UInt8 && layout == TensorLayout::Chw16c)
      dumpImpl<uint8_t, TensorLayout::Chw16c>(hostPtr, filename);
    else if (dataType == DataType::UInt8 && layout == TensorLayout::Chw32c)
      dumpImpl<uint8_t, TensorLayout::Chw32c>(hostPtr, filename);
    else if (dataType == DataType::UInt8 && layout == TensorLayout::hwc)
      dumpImpl<uint8_t, TensorLayout::hwc>(hostPtr, filename);
    else if (dataType == DataType::Int8 && layout == TensorLayout::hwc)
      dumpImpl<int8_t, TensorLayout::hwc>(hostPtr, filename);
    else if (dataType == DataType::Int8 && layout == TensorLayout::chw)
      dumpImpl<int8_t, TensorLayout::chw>(hostPtr, filename);
    else
      throw std::runtime_error("tensor dump not supported for this layout/datatype combination");
  }

  template<typename T, TensorLayout accessorLayout>
  void Tensor::dumpImpl(const void* hostPtr, const std::string& filename) const
  {
    // Construct the accessor with padded dimensions so its byte strides match the actual
    // memory layout; iterate only the logical extents below to skip any spatial padding.
    const TensorAccessor3D<DataTypeOf<T>::value, accessorLayout> acc(
      const_cast<void*>(hostPtr), getPaddedC(), getPaddedH(), getPaddedW());

    // Repack into a contiguous CHW array at the original element type (no conversion)
    const int C = getC(), H = getH(), W = getW();
    std::vector<T> data;
    data.reserve(size_t(C) * H * W);
    for (int c = 0; c < C; ++c)
      for (int h = 0; h < H; ++h)
        for (int w = 0; w < W; ++w)
          data.push_back(acc(c, h, w));

    const int shape[3] = {C, H, W};
    writeNumpyFile(filename + ".npy", data.data(), sizeof(T), data.size(), numpyDtype<T>(), 3, shape);
  }

#endif

  // -----------------------------------------------------------------------------------------------
  // HostTensor
  // -----------------------------------------------------------------------------------------------

  HostTensor::HostTensor(const TensorDesc& desc)
    : Tensor(desc),
      ptr(alignedMalloc(getByteSize())),
      shared(false) {}

  HostTensor::HostTensor(const TensorDesc& desc, void* data)
    : Tensor(desc),
      ptr(data),
      shared(true) {}

  HostTensor::~HostTensor()
  {
    if (!shared)
      alignedFree(ptr);
  }

  Ref<Tensor> HostTensor::toDevice(Engine* engine, Storage storage)
  {
    const size_t byteSize = getByteSize();
    auto bufferCopy = engine->newBuffer(byteSize, storage);
    bufferCopy->write(0, byteSize, getPtr());
    return engine->newTensor(bufferCopy, getDesc());
  }

  // -----------------------------------------------------------------------------------------------
  // DeviceTensor
  // -----------------------------------------------------------------------------------------------

  DeviceTensor::DeviceTensor(Engine* engine, const TensorDesc& desc, Storage storage)
    : Tensor(desc)
  {
    buffer = engine->newBuffer(getByteSize(), storage);
    ptr = buffer->getPtr();
  }

  DeviceTensor::DeviceTensor(const Ref<Buffer>& buffer, const TensorDesc& desc, size_t byteOffset)
    : Tensor(buffer, desc, byteOffset)
  {
    if (!isRangeValid(byteOffset, getByteSize(), buffer->getByteSize()))
      throw Exception(Error::InvalidArgument, "buffer range is out of bounds");

    ptr = static_cast<char*>(buffer->getPtr()) + byteOffset;
  }

  void DeviceTensor::postRealloc()
  {
    if (buffer)
    {
      // The buffer is null if reallocating its heap has failed, in which case the tensor must
      // become null as well instead of pointing to a bogus address
      char* bufferPtr = static_cast<char*>(buffer->getPtr());
      ptr = bufferPtr ? bufferPtr + byteOffset : nullptr;
    }
  }

OIDN_NAMESPACE_END
