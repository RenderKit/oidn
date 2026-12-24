// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/image_accessor.h"
#include "sycl_ops.h"
#include "sycl_common.h"

OIDN_NAMESPACE_BEGIN
OIDN_ARCH_XE_NAMESPACE_BEGIN

  // Copies a row block of BW pixels per work-item, converting the data type if needed
  template<int C>
  struct SYCLImageCopyKernel
  {
    static constexpr int BW = 16;

    ImageAccessor src;
    ImageAccessor dst;

    oidn_inline void operator ()(const WorkGroupItem<2>& it) const SYCL_ESIMD_FUNCTION
    {
      const int h = it.getGlobalID<0>();
      const simd<int, BW> w(it.getGlobalID<1>() * BW, 1);
      const simd_mask<BW> mask = w < dst.W;

      dst.store(h, w, src.template load<C>(h, w, mask), mask);
    }
  };

  template<typename EngineT>
  class SYCLImageCopy final : public ImageCopy
  {
  public:
    explicit SYCLImageCopy(EngineT* engine)
      : engine(engine) {}

    Engine* getEngine() const override { return engine; }

    void submitKernels(const Ref<CancellationToken>& ct) override
    {
      check();
      if (src->getC() != dst->getC())
        throw std::invalid_argument("image copy source and destination channel counts do not match");

      switch (dst->getC())
      {
      case 1: submitKernel<1>(); break;
      case 2: submitKernel<2>(); break;
      case 3: submitKernel<3>(); break;
      case 4: submitKernel<4>(); break;
      default:
        throw std::invalid_argument("unsupported number of image channels");
      }
    }

  private:
    template<int C>
    void submitKernel()
    {
      using Kernel = SYCLImageCopyKernel<C>;

      Kernel kernel;
      kernel.src = *src;
      kernel.dst = *dst;

      const WorkDim<2> groupCount{int(dst->getH()), ceil_div(int(dst->getW()), Kernel::BW)};
      engine->submitESIMDKernel(groupCount, WorkDim<2>(1, 1), kernel);
    }

    EngineT* engine;
  };

  template<typename EngineT>
  Ref<ImageCopy> newSYCLImageCopy(EngineT* engine)
  {
    return makeRef<SYCLImageCopy<EngineT>>(engine);
  }

OIDN_ARCH_XE_NAMESPACE_END
OIDN_NAMESPACE_END
