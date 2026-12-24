// Copyright 2022 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "tensor_reorder.h"

OIDN_NAMESPACE_BEGIN

  template<DataType srcType, DataType dstType, TensorLayout srcLayout, TensorLayout dstLayout>
  bool tryReorderWeight(Tensor& src, int srcBeginI, int srcI, Tensor& dst, int dstBeginI, int dstI)
  {
    assert(srcBeginI + srcI <= src.getPaddedI());
    assert(dstBeginI + dstI <= dst.getPaddedI());

    if (src.getDataType() != srcType || src.getLayout() != srcLayout ||
        dst.getDataType() != dstType || dst.getLayout() != dstLayout)
      return false;

    using SrcT = typename StorageTypeOf<srcType>::Type;
    using DstT = typename StorageTypeOf<dstType>::Type;

    TensorAccessor4D<srcType, srcLayout> srcAcc = src;
    TensorAccessor4D<dstType, dstLayout> dstAcc = dst;

    for (int o = 0; o < dstAcc.O; ++o)
    {
      for (int i = 0; i < dstI; ++i)
      {
        for (int h = 0; h < dstAcc.H; ++h)
        {
          for (int w = 0; w < dstAcc.W; ++w)
          {
            SrcT value;
            if (o < srcAcc.O && i < srcI)
              value = srcAcc(o, srcBeginI + i, h, w);
            else
              value = 0; // padding

            dstAcc(o, dstBeginI + i, h, w) = DstT(value);
          }
        }
      }
    }

    return true;
  }


  void reorderWeight(Tensor& src, int srcBeginI, int srcI, Tensor& dst, int dstBeginI, int dstI)
  {
    bool ok =
      tryReorderWeight<DataType::Float16, DataType::Float16, TensorLayout::oihw, TensorLayout::oihw>          (src, srcBeginI, srcI, dst, dstBeginI, dstI) ||
      tryReorderWeight<DataType::Float16, DataType::Float32, TensorLayout::oihw, TensorLayout::oihw>          (src, srcBeginI, srcI, dst, dstBeginI, dstI) ||
      tryReorderWeight<DataType::Float16, DataType::Float16, TensorLayout::oihw, TensorLayout::OIhw8i8o>      (src, srcBeginI, srcI, dst, dstBeginI, dstI) ||
      tryReorderWeight<DataType::Float16, DataType::Float32, TensorLayout::oihw, TensorLayout::OIhw8i8o>      (src, srcBeginI, srcI, dst, dstBeginI, dstI) ||
      tryReorderWeight<DataType::Float16, DataType::Float16, TensorLayout::oihw, TensorLayout::OIhw16i16o>    (src, srcBeginI, srcI, dst, dstBeginI, dstI) ||
      tryReorderWeight<DataType::Float16, DataType::Float32, TensorLayout::oihw, TensorLayout::OIhw16i16o>    (src, srcBeginI, srcI, dst, dstBeginI, dstI) ||
      tryReorderWeight<DataType::Float16, DataType::Float16, TensorLayout::oihw, TensorLayout::OIhw2o8i8o2i>  (src, srcBeginI, srcI, dst, dstBeginI, dstI) ||
      tryReorderWeight<DataType::Float16, DataType::Float16, TensorLayout::oihw, TensorLayout::OIhw8i16o2i>   (src, srcBeginI, srcI, dst, dstBeginI, dstI) ||
      tryReorderWeight<DataType::Float16, DataType::Float16, TensorLayout::oihw, TensorLayout::OIhw2o16i16o2i>(src, srcBeginI, srcI, dst, dstBeginI, dstI) ||
      tryReorderWeight<DataType::Float16, DataType::Float32, TensorLayout::oihw, TensorLayout::IOhw8i8o>      (src, srcBeginI, srcI, dst, dstBeginI, dstI) ||
      tryReorderWeight<DataType::Float16, DataType::Float32, TensorLayout::oihw, TensorLayout::IOhw16i16o>    (src, srcBeginI, srcI, dst, dstBeginI, dstI) ||
      tryReorderWeight<DataType::Float16, DataType::Float16, TensorLayout::oihw, TensorLayout::ohwi>          (src, srcBeginI, srcI, dst, dstBeginI, dstI) ||
      tryReorderWeight<DataType::Float16, DataType::Float32, TensorLayout::oihw, TensorLayout::ohwi>          (src, srcBeginI, srcI, dst, dstBeginI, dstI) ||
      tryReorderWeight<DataType::Int8,    DataType::Int8,    TensorLayout::oihw, TensorLayout::OIhw32i32o>    (src, srcBeginI, srcI, dst, dstBeginI, dstI) ||
      tryReorderWeight<DataType::Int8,    DataType::Int8,    TensorLayout::oihw, TensorLayout::OIhw4o8i8o4i>  (src, srcBeginI, srcI, dst, dstBeginI, dstI) ||
      tryReorderWeight<DataType::Int8,    DataType::Int8,    TensorLayout::oihw, TensorLayout::OIhw2o8i16o4i> (src, srcBeginI, srcI, dst, dstBeginI, dstI);

    if (!ok)
      throw std::logic_error("unsupported weight layout or data type");
  }

  void reorderWeight(Tensor& src, Tensor& dst)
  {
    reorderWeight(src, 0, src.getI(), dst, 0, dst.getPaddedI());
  }

  template<DataType srcType, DataType dstType>
  bool tryReorderBias(Tensor& src, Tensor& dst)
  {
    if (src.getDataType() != srcType || dst.getDataType() != dstType)
      return false;

    TensorAccessor1D<srcType> srcAcc = src;
    TensorAccessor1D<dstType> dstAcc = dst;

    const int srcX = src.getX();

    for (int x = 0; x < srcX; ++x)
      dstAcc(x) = srcAcc(x);

    for (int x = srcX; x < dstAcc.X; ++x)
      dstAcc(x) = 0; // padding

    return true;
  }

  void reorderBias(Tensor& src, Tensor& dst)
  {
    bool ok = src.getLayout() == TensorLayout::x && dst.getLayout() == TensorLayout::x &&
      (tryReorderBias<DataType::Float16, DataType::Float16>(src, dst) ||
       tryReorderBias<DataType::Float16, DataType::Float32>(src, dst) ||
       tryReorderBias<DataType::Float32, DataType::Float32>(src, dst) ||
       tryReorderBias<DataType::Float32, DataType::Float16>(src, dst));

    if (!ok)
      throw std::logic_error("unsupported bias layout or data type");
  }

OIDN_NAMESPACE_END
