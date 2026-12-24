// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/tensor_accessor.h"
#include "sycl_ops.h"
#include "sycl_common.h"

OIDN_NAMESPACE_BEGIN
OIDN_ARCH_XE_NAMESPACE_BEGIN

  // Fills 4-byte aligned memory with a byte value, one block per work-item
  struct SYCLMemsetKernel
  {
    static constexpr int blockSize = 64; // dwords
    static constexpr int groupSize = 16;

    uint32_t* ptr;
    uint32_t size;  // dwords
    uint32_t value; // byte value replicated to all bytes

    oidn_inline void operator ()(const WorkGroupItem<1>& it) const SYCL_ESIMD_FUNCTION
    {
      const uint32_t offset = uint32_t(it.getGlobalID()) * blockSize;
      if (offset + blockSize <= size)
        storeBlock<uint32_t, blockSize>(ptr + offset, simd<uint32_t, blockSize>(value));
      else if (offset < size)
        storeTail<blockSize / 2>(ptr + offset, size - offset);
    }

    // Stores the remaining dwords as a sequence of power-of-two sized blocks
    template<int N>
    oidn_inline void storeTail(uint32_t* tailPtr, uint32_t tailSize) const SYCL_ESIMD_FUNCTION
    {
      if (tailSize & N)
      {
        storeBlock<uint32_t, N>(tailPtr, simd<uint32_t, N>(value));
        tailPtr += N;
      }
      if constexpr (N > 1)
        storeTail<N / 2>(tailPtr, tailSize);
    }
  };

  template<typename EngineT>
  void submitSYCLMemset(EngineT* engine, void* ptr, int value, size_t byteSize)
  {
    using Kernel = SYCLMemsetKernel;

    if (byteSize == 0)
      return;
    if (reinterpret_cast<uintptr_t>(ptr) % sizeof(uint32_t) != 0 || byteSize % sizeof(uint32_t) != 0)
      throw std::invalid_argument("memset range must be 4-byte aligned");

    // Split large ranges into multiple dispatches to respect the maximum group count
    constexpr size_t groupByteSize = Kernel::groupSize * Kernel::blockSize * sizeof(uint32_t);
    constexpr size_t maxDispatchSize = size_t(EngineT::maxNumGroups) * Kernel::groupSize * Kernel::blockSize;
    const uint32_t value32 = uint32_t(uint8_t(value)) * 0x01010101u;
    uint32_t* dwordPtr = static_cast<uint32_t*>(ptr);

    for (size_t offset = 0, size = byteSize / sizeof(uint32_t); offset < size; offset += maxDispatchSize)
    {
      Kernel kernel;
      kernel.ptr   = dwordPtr + offset;
      kernel.size  = uint32_t(min(size - offset, maxDispatchSize));
      kernel.value = value32;

      const int groupCount =
        int((size_t(kernel.size) * sizeof(uint32_t) + groupByteSize - 1) / groupByteSize);
      engine->submitESIMDKernel(WorkDim<1>(groupCount), WorkDim<1>(Kernel::groupSize), kernel);
    }
  }

OIDN_ARCH_XE_NAMESPACE_END
OIDN_NAMESPACE_END
