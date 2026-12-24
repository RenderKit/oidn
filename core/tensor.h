// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "buffer.h"
#include "tensor_desc.h"
#include "tensor_accessor.h"
#include <unordered_map>
#include <iostream>

// Debug: uncomment to dump each op's output tensor after graph submit
//#define OIDN_DEBUG_DUMP_TENSORS

OIDN_NAMESPACE_BEGIN

  class Engine;

  class Tensor : public Memory, protected TensorDesc
  {
  public:
    virtual void* getPtr() const = 0;

    oidn_inline const TensorDesc& getDesc() const { return *this; }
    oidn_inline const TensorDims& getDims() const { return dims; }
    oidn_inline TensorLayout getLayout() const { return layout; }
    oidn_inline DataType getDataType() const { return dataType; }

    using TensorDesc::getRank;
    using TensorDesc::getX;
    using TensorDesc::getPaddedX;
    using TensorDesc::getO;
    using TensorDesc::getPaddedO;
    using TensorDesc::getI;
    using TensorDesc::getPaddedI;
    using TensorDesc::getC;
    using TensorDesc::getPaddedC;
    using TensorDesc::getH;
    using TensorDesc::getW;
    using TensorDesc::getNumElements;
    using TensorDesc::getByteSize;

    template<DataType accessorDataType>
    operator TensorAccessor1D<accessorDataType>()
    {
      if (layout != TensorLayout::x || dataType != accessorDataType)
        throw std::logic_error("incompatible tensor accessor");
      return TensorAccessor1D<accessorDataType>(getPtr(), getPaddedX());
    }

    template<DataType accessorDataType, TensorLayout accessorLayout>
    operator TensorAccessor3D<accessorDataType, accessorLayout>()
    {
      if (layout != accessorLayout || dataType != accessorDataType)
        throw std::logic_error("incompatible tensor accessor");
      // Use padded H/W so byte strides are correct when the tensor has spatial padding
      // (e.g. pyramid levels, whose rows are padded for Xe2+ 2D block loads/stores).
      // For tensors without H/W padding, paddedH == H and paddedW == W so behavior is unchanged.
      return TensorAccessor3D<accessorDataType, accessorLayout>(getPtr(), getPaddedC(), getPaddedH(), getPaddedW());
    }

    template<DataType accessorDataType, TensorLayout accessorLayout>
    operator TensorAccessor4D<accessorDataType, accessorLayout>()
    {
      if (layout != accessorLayout || dataType != accessorDataType)
        throw std::logic_error("incompatible tensor accessor");
      return TensorAccessor4D<accessorDataType, accessorLayout>(getPtr(), getPaddedO(), getPaddedI(), getH(), getW());
    }

    operator ispc::TensorAccessor1D();
    operator ispc::TensorAccessor3D_chw();
    operator ispc::TensorAccessor3D_ChwBc();
    operator ispc::TensorAccessor4D_IOhwBiBo();
    operator ispc::TensorAccessor4D_OIhwPoQiRoSi();

    virtual Ref<Tensor> toDevice(Engine* engine, Storage storage = Storage::Device);

    // Debug
  #if defined(OIDN_DEBUG_DUMP_TENSORS)
    uint32_t getHash() const;
    void dump(const std::string& filename) const;
  #endif

  protected:
    explicit Tensor(const TensorDesc& desc);
    Tensor(const Ref<Buffer>& buffer, const TensorDesc& desc, size_t byteOffset = 0);

  private:
  #if defined(OIDN_DEBUG_DUMP_TENSORS)
    template<typename T, TensorLayout layout>
    void dumpImpl(const void* hostPtr, const std::string& filename) const;
  #endif
  };

  class HostTensor final : public Tensor
  {
  public:
    explicit HostTensor(const TensorDesc& desc);
    HostTensor(const TensorDesc& desc, void* data);
    ~HostTensor();

    void* getPtr() const override { return ptr; }

    Ref<Tensor> toDevice(Engine* engine, Storage storage = Storage::Device) override;

  private:
    void* ptr;   // pointer to the tensor data
    bool shared; // data owned and shared by the user
  };

  class DeviceTensor final : public Tensor
  {
  public:
    DeviceTensor(Engine* engine, const TensorDesc& desc, Storage storage);
    DeviceTensor(const Ref<Buffer>& buffer, const TensorDesc& desc, size_t byteOffset = 0);

    void* getPtr() const override { return ptr; }

  private:
    void postRealloc() override;

    void* ptr; // pointer to the tensor data
  };

  using TensorMap = std::unordered_map<std::string, Ref<Tensor>>;

OIDN_NAMESPACE_END
