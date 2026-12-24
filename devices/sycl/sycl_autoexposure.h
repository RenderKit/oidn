// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/tensor_accessor.h"
#include "core/image_accessor.h"
#include "core/color.h"
#include "sycl_ops.h"
#include "sycl_common.h"

OIDN_NAMESPACE_BEGIN
OIDN_ARCH_XE_NAMESPACE_BEGIN

  // Sums a vector by repeated halving (x[i] += x[i + N/2]), which is the order of a tree reduction
  // over N work-items
  template<typename T, int N>
  oidn_inline T treeReduceSum(simd<T, N> x)
  {
    if constexpr (N == 1)
      return x[0];
    else
      return treeReduceSum<T, N / 2>(x.template select<N / 2, 1>(0) + x.template select<N / 2, 1>(N / 2));
  }

  // Averages the luminance of the pixels of a bin of the image (see core/autoexposure.h), one bin per
  // work-item. The sum is a tree reduction over the bin in row-major order.
  template<ImageStorage storage>
  struct SYCLAutoexposureDownsampleKernel
  {
    static constexpr int maxBinSize = AutoexposureParams::maxBinSize;

    ReadImageAccessor<storage> src;
    float* bins;
    int numBinsH, numBinsW;

    static constexpr auto images = std::make_tuple(&SYCLAutoexposureDownsampleKernel::src);

    oidn_inline void operator ()(const WorkGroupItem<2>& it) const SYCL_ESIMD_FUNCTION
    {
      const int binH = it.getGlobalID<0>();
      const int binW = it.getGlobalID<1>();
      if (binH >= numBinsH || binW >= numBinsW)
        return;

      const int beginH = binH * src.H / numBinsH;
      const int beginW = binW * src.W / numBinsW;
      const int endH = (binH+1) * src.H / numBinsH;
      const int endW = (binW+1) * src.W / numBinsW;

      const simd<int, maxBinSize> w(beginW, 1);
      const simd_mask<maxBinSize> mask = w < endW;

      // Luminance of the bin pixels in row-major order, 0 outside the bin
      simd<float, maxBinSize * maxBinSize> L = 0;

      #pragma unroll
      for (int i = 0; i < maxBinSize; ++i)
      {
        const int h = beginH + i;
        if (h < endH)
        {
          vec3<simd<float, maxBinSize>> c = src.load3(h, w, mask);
          c = clamp(nan_to_zero(c), 0.f, FLT_MAX); // sanitize
          simd<float, maxBinSize> rowL = 0.212671f * c.x + 0.715160f * c.y + 0.072169f * c.z;
          rowL.merge(0.f, !mask);
          L.template select<maxBinSize, 1>(i * maxBinSize) = rowL;
        }
      }

      const float avgL = treeReduceSum(L) / float((endH - beginH) * (endW - beginW));
      storeBlock<float, 1>(&bins[binH * numBinsW + binW], avgL);
    }
  };

  // Reductions of the autoexposure, as tree reductions over the groupSize work-items of a work-group
  // (threads of simdWidth work-items sum in the order of a scalar tree reduction):
  //   - Sums the log2 of the bin luminances of a work-group striding over the bins, and counts the bins
  //     taken into account.
  //   - With final, reduces the sums and counts of the work-groups in a single work-group, and
  //     computes the exposure.
  template<int groupSize, bool final>
  struct SYCLAutoexposureReduceKernel
  {
    static constexpr int simdWidth = 32;
    static constexpr int threadCount = groupSize / simdWidth;

    const float* bins;
    float* sums;
    int* counts;
    float* result;         // final only
    int size;              // bins, or work-groups with final
    int groupCount;
    float smoothingWeight; // of the new value (1 = no smoothing), see Autoexposure::setSmoothing

    oidn_inline void operator ()(const WorkGroupItem<1>& it) const SYCL_ESIMD_FUNCTION
    {
      constexpr uint32_t countsOffset = groupSize * sizeof(float); // in SLM
      slm_init<groupSize * (sizeof(float) + sizeof(int))>();

      const int threadID = it.getLocalID();
      const int groupID  = it.getGroupID();

      // Sums and counts of the work-items of the thread
      simd<float, simdWidth> threadSums = 0;
      simd<int, simdWidth> threadCounts = 0;

      if constexpr (final)
      {
        const simd<int, simdWidth> index(threadID * simdWidth, 1);
        const simd_mask<simdWidth> mask = index < size;
        const simd<uint32_t, simdWidth> offset = simd<uint32_t, simdWidth>(index) * uint32_t(sizeof(float));
        threadSums = lsc_gather<float>(sums, offset, mask);
        threadCounts = lsc_gather<int>(counts, offset, mask);
        threadSums.merge(0.f, !mask);
        threadCounts.merge(0, !mask);
      }
      else
      {
        for (int i = groupID * groupSize + threadID * simdWidth; i < size; i += groupCount * groupSize)
        {
          simd<float, simdWidth> L;
          simd_mask<simdWidth> mask = 1;
          if (i + simdWidth <= size)
            L = loadBlock<float, simdWidth>(bins + i);
          else
          {
            const simd<int, simdWidth> index(i, 1);
            mask = index < size;
            L = lsc_gather<float>(bins, simd<uint32_t, simdWidth>(index) * uint32_t(sizeof(float)), mask);
          }

          const simd_mask<simdWidth> valid = mask & (L > AutoexposureParams::eps);
          threadSums.merge(threadSums + esimd::log2(L), valid);
          threadCounts.merge(threadCounts + 1, valid);
        }
      }

      // Tree reduction of the work-group: the halves are summed in SLM until a thread's worth of
      // work-items is left, which thread 0 sums in registers
      slm_block_store<float, simdWidth>(threadID * simdWidth * sizeof(float), threadSums);
      slm_block_store<int, simdWidth>(countsOffset + threadID * simdWidth * sizeof(int), threadCounts);

      #pragma unroll
      for (int i = groupSize / 2; i >= simdWidth; i /= 2)
      {
        barrier();
        if (threadID * simdWidth < i)
        {
          const uint32_t offsetA = threadID * simdWidth;
          const uint32_t offsetB = offsetA + i;
          simd<float, simdWidth> sumsAB =
            slm_block_load<float, simdWidth>(offsetA * sizeof(float)) +
            slm_block_load<float, simdWidth>(offsetB * sizeof(float));
          simd<int, simdWidth> countsAB =
            slm_block_load<int, simdWidth>(countsOffset + offsetA * sizeof(int)) +
            slm_block_load<int, simdWidth>(countsOffset + offsetB * sizeof(int));
          slm_block_store<float, simdWidth>(offsetA * sizeof(float), sumsAB);
          slm_block_store<int, simdWidth>(countsOffset + offsetA * sizeof(int), countsAB);
        }
      }

      barrier();
      if (threadID != 0)
        return;
      const float sum = treeReduceSum(slm_block_load<float, simdWidth>(0));
      const int count = treeReduceSum(slm_block_load<int, simdWidth>(countsOffset));

      if constexpr (final)
      {
        // Fall back to the previous (persisted) exposure, or 1 when unsmoothed, if no valid estimate
        // can be made (e.g. for a black image)
        const float prev = (smoothingWeight < 1.f) ? loadBlock<float, 1>(result)[0] : 1.f;
        float value = (count > 0) ? (AutoexposureParams::key / esimd::exp2(sum / float(count))) : prev;
        if (!(value > 0.f && value <= FLT_MAX)) // not finite or not positive
          value = prev;

        // Smooth the brightness (inverse exposure) so near-black frames do not dominate the average
        value = (smoothingWeight >= 1.f) ? value
                                         : 1.f / (smoothingWeight / value + (1.f - smoothingWeight) / prev);
        storeBlock<float, 1>(result, value);
      }
      else
      {
        storeBlock<float, 1>(&sums[groupID], sum);
        storeBlock<int, 1>(&counts[groupID], count);
      }
    }
  };

  template<typename EngineT>
  class SYCLAutoexposure final : public Autoexposure
  {
  public:
    // Work-group size of the reductions, which determines their summation order
    static constexpr int groupSize = 1024;

    using ReduceKernel      = SYCLAutoexposureReduceKernel<groupSize, false>;
    using ReduceFinalKernel = SYCLAutoexposureReduceKernel<groupSize, true>;

    SYCLAutoexposure(EngineT* engine, const ImageDesc& srcDesc)
      : Autoexposure(srcDesc),
        engine(engine)
    {
      groupCount = min(ceil_div(numBins, groupSize), groupSize);
      scratchByteSize = numBins * sizeof(float) + groupCount * (sizeof(float) + sizeof(int));
    }

    Engine* getEngine() const override { return engine; }

    size_t getScratchByteSize() override
    {
      return scratchByteSize;
    }

    void setScratch(const Ref<Buffer>& scratch) override
    {
      if (scratch->getByteSize() < getScratchByteSize())
        throw std::invalid_argument("autoexposure scratch buffer too small");
      this->scratch = scratch;
    }

    void submitKernels(const Ref<CancellationToken>& ct) override
    {
      if (!src)
        throw std::logic_error("autoexposure source not set");
      if (!dst)
        throw std::logic_error("autoexposure destination not set");
      if (!scratch)
        throw std::logic_error("autoexposure scratch not set");

      float* bins = (float*)scratch->getPtr();
      float* sums = (float*)((char*)bins + numBins * sizeof(float));
      int* counts = (int*)((char*)sums + groupCount * sizeof(float));

      dispatchImageStorage<EngineT>(src->isTexture(), [&](auto storage)
      {
        SYCLAutoexposureDownsampleKernel<storage> downsample;
        downsample.src      = *src;
        downsample.bins     = bins;
        downsample.numBinsH = numBinsH;
        downsample.numBinsW = numBinsW;
      #if defined(OIDN_ARCH_XEHPG)
        const WorkDim<2> groupSize{1, 1};
      #else
        const WorkDim<2> groupSize{2, 4};
      #endif
        const WorkDim<2> groupCount{ceil_div(numBinsH, groupSize[0]), ceil_div(numBinsW, groupSize[1])};
        engine->submitESIMDKernel(groupCount, groupSize, downsample);
      });

      ReduceKernel reduce;
      reduce.bins            = bins;
      reduce.sums            = sums;
      reduce.counts          = counts;
      reduce.result          = nullptr;
      reduce.size            = numBins;
      reduce.groupCount      = groupCount;
      reduce.smoothingWeight = 1.f;

      ReduceFinalKernel reduceFinal;
      reduceFinal.bins            = nullptr;
      reduceFinal.sums            = sums;
      reduceFinal.counts          = counts;
      reduceFinal.result          = getDstPtr();
      reduceFinal.size            = groupCount;
      reduceFinal.groupCount      = 1;
      reduceFinal.smoothingWeight = smoothingWeight;

      engine->submitESIMDKernel(WorkDim<1>(groupCount), WorkDim<1>(ReduceKernel::threadCount), reduce);
      engine->submitESIMDKernel(WorkDim<1>(1), WorkDim<1>(ReduceFinalKernel::threadCount), reduceFinal);
    }

  private:
    EngineT* engine;
    int groupCount;
    size_t scratchByteSize;
    Ref<Buffer> scratch;
  };

  template<typename EngineT>
  Ref<Autoexposure> newSYCLAutoexposure(EngineT* engine, const ImageDesc& srcDesc)
  {
    return makeRef<SYCLAutoexposure<EngineT>>(engine, srcDesc);
  }

OIDN_ARCH_XE_NAMESPACE_END
OIDN_NAMESPACE_END
