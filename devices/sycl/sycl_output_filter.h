// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/output_filter.h"
#include "core/image_accessor.h"
#include "core/tensor_accessor.h"
#include "core/kpunet_model.h"
#include "sycl_ops.h"
#include "sycl_common.h"

OIDN_NAMESPACE_BEGIN
OIDN_ARCH_XE_NAMESPACE_BEGIN

  // Kernel-predicting filter of a pyramid level (see core/output_filter.h), in FP32:
  //   filtered = sum_{kh,kw} softmax(features[:K*K])[kh * K + kw] * fine[h + kh - K/2, w + kw - K/2]
  //   upsampled = sum_{j,i} softmax(features[K*K:K*K+4])[2j + i] * coarse[floor((h-1)/2)+j, floor((w-1)/2)+i]
  //   out      = blend ? filtered + sigmoid(features[K*K+4]) * (upsampled - filtered) : filtered
  // Both levels are clamped to the edge. The coarsest and middle levels write an FP16 tensor, the
  // finest one the output image, clamped to >= 0 and rounded to FP16, and with storeHistory also the
  // packed history record of the recurrence (combining the unclamped output with the hidden state
  // updated by InputPyramid).
  //
  // A work-item computes a BOH x BOW block from the fine block with the K/2 halo of the filter and
  // the coarse block with the 1-pixel halo of the upsample, both loaded as 2D blocks. C is the
  // channel count of the image (1-4), whose channels share the filter and upsample weights.
  template<OutputFilterVariant variant, int K, int C, bool storeHistory, ImageStorage storage>
  struct SYCLOutputFilterKernel
  {
    static_assert(C >= 1 && C <= 4, "the filtered image must have 1 to 4 channels");

    static constexpr bool blend   = (variant != OutputFilterVariant::Coarsest);
    static constexpr bool toImage = (variant == OutputFilterVariant::Finest);

    // Feature channels: the K*K filter taps, plus the 4 learned upsample taps and blend weight on
    // every level but the coarsest. They are gathered rounded up to the channel alignment of the
    // tensor, as 4 (K=3) or 8 (K=5) dwords per pixel.
    using Feat = KPUNetFeatures<storeHistory, K>;
    static constexpr int N = Feat::kernelC;
    static constexpr int featC = blend ? Feat::middleC : Feat::coarsestC;
    static constexpr int featLoadC = round_up(featC, feConvDstCAlignment);
    static_assert(featLoadC <= 32, "too many feature channels for one gather");

    static constexpr int BOW = 16; // SIMD width
  #if defined(OIDN_ARCH_XEHPG)
    // An Xe-HPG GRF is half as large, so 2 rows fit (the 5x5 filter only in large GRF)
    static constexpr int BOH = 2;
  #else
    static constexpr int BOH = (K > 3) ? 2 : 4;
  #endif
    static_assert(BOH % 2 == 0, "the coarse block must be whole rows");

    // Fine block with the halo of the filter, coarse block with the halo of the upsample
    static constexpr int halo = K / 2;
    static constexpr int BFH = BOH + 2 * halo, BFW = BOW + 2 * halo;
    static constexpr int BCH = BOH / 2 + 2,    BCW = BOW / 2 + 2;

    TensorAccessor3D<DataType::Float16, TensorLayout::chw> fine;
    TensorAccessor3D<DataType::Int8, TensorLayout::hwc> features;  // E3M4 logits
    TensorAccessor3D<DataType::Float16, TensorLayout::chw> coarse; // blend only
    TensorAccessor3D<DataType::Float16, TensorLayout::chw> dst;    // not toImage
    WriteImageAccessor<storage> dstImage;                          // toImage only
    // Output history tensor (storeHistory only): FP16 output padded to 4 channels (8 B/px HWC)
    TensorAccessor3D<DataType::Float16, TensorLayout::hwc> history;
    int fineW;        // logical widths of the levels
    int coarseW;

    static constexpr auto images = std::make_tuple(&SYCLOutputFilterKernel::dstImage);

    // Replaces the parts of a BH x BW block at (h, w) outside a level of H x W pixels by the nearest
    // ones inside, which are at most margin columns and rows away on the left and the top
    template<int BH, int BW, int margin>
    static oidn_inline void clampToEdge(simd<float, BH * BW>& block, int h, int w, int H, int W)
    {
      if (w >= 0 && W - w >= BW && h >= 0 && H - h >= BH)
        return;
      if (w < 0)
      {
        #pragma unroll
        for (int bw = margin - 1; bw >= 0; --bw)
          if (w + bw < 0)
            block.template select<BH, BW>(bw) = block.template select<BH, BW>(bw + 1);
      }
      if (W - w < BW)
      {
        #pragma unroll
        for (int bw = 1; bw < BW; ++bw)
          if (bw >= W - w)
            block.template select<BH, BW>(bw) = block.template select<BH, BW>(bw - 1);
      }
      if (h < 0)
      {
        #pragma unroll
        for (int bh = margin - 1; bh >= 0; --bh)
          if (h + bh < 0)
            block.template select<BW, 1>(bh * BW) = block.template select<BW, 1>((bh + 1) * BW);
      }
      if (H - h < BH)
      {
        #pragma unroll
        for (int bh = 1; bh < BH; ++bh)
          if (bh >= H - h)
            block.template select<BW, 1>(bh * BW) = block.template select<BW, 1>((bh - 1) * BW);
      }
    }

    // Returns channel c of the learned 2x2 upsample of the coarse level at the block. For fine pixel
    // (h0 + boh, w0 + bow), the lower integer coarse neighbor is (floor((h0+boh-1)/2), floor((w0+bow-1)/2)):
    // relative to the coarse block at (h0/2 - 1, w0/2 - 1), row r = (boh + 1) >> 1 and columns k, k+1
    // for even output columns 2k, or k+1, k+2 for odd output columns 2k+1.
    oidn_inline simd<float, BOW * BOH> upsample(
      int c, int h0, int w0,
      std::array<simd<float, BOW * BOH>, Feat::upsampleC>& upTaps) const SYCL_ESIMD_FUNCTION
    {
      const int h = h0 / 2 - 1;
      const int w = w0 / 2 - 1; // odd

      simd<float, BCH * BCW> block(coarse.loadBlock2D<BCH, BCW, 1>(c, h, w));
      clampToEdge<BCH, BCW, 1>(block, h, w, coarse.H, coarseW);

      simd<float, BOW * BOH> dst;
      #pragma unroll
      for (int boh = 0; boh < BOH; ++boh)
      {
        const int r = (boh + 1) >> 1;
        const simd<float, BOW / 2> c00 = block.template select<BOW / 2, 1>(r * BCW + 0);
        const simd<float, BOW / 2> c01 = block.template select<BOW / 2, 1>(r * BCW + 1);
        const simd<float, BOW / 2> c02 = block.template select<BOW / 2, 1>(r * BCW + 2);
        const simd<float, BOW / 2> c10 = block.template select<BOW / 2, 1>((r + 1) * BCW + 0);
        const simd<float, BOW / 2> c11 = block.template select<BOW / 2, 1>((r + 1) * BCW + 1);
        const simd<float, BOW / 2> c12 = block.template select<BOW / 2, 1>((r + 1) * BCW + 2);

        dst.template select<BOW / 2, 2>(boh * BOW + 0) =
          c00 * upTaps[0].template select<BOW / 2, 2>(boh * BOW + 0) +
          c01 * upTaps[1].template select<BOW / 2, 2>(boh * BOW + 0) +
          c10 * upTaps[2].template select<BOW / 2, 2>(boh * BOW + 0) +
          c11 * upTaps[3].template select<BOW / 2, 2>(boh * BOW + 0);
        dst.template select<BOW / 2, 2>(boh * BOW + 1) =
          c01 * upTaps[0].template select<BOW / 2, 2>(boh * BOW + 1) +
          c02 * upTaps[1].template select<BOW / 2, 2>(boh * BOW + 1) +
          c11 * upTaps[2].template select<BOW / 2, 2>(boh * BOW + 1) +
          c12 * upTaps[3].template select<BOW / 2, 2>(boh * BOW + 1);
      }
      return dst;
    }

    // Stores the output history of the block (4ch HWC FP16), keeping pixels outside the output image zero
    oidn_inline void storeHistoryRecords(int h0, int w0, vec_simd<C, float, BOW * BOH> out) const
      SYCL_ESIMD_FUNCTION
    {
      if (w0 >= dstImage.W)
        return;
      const simd_mask<BOW> wMask = simd<int, BOW>(w0, 1) < dstImage.W;

      #pragma unroll
      for (int boh = 0; boh < BOH; ++boh)
      {
        const int h = h0 + boh;
        if (h >= dstImage.H)
          break;

        simd<float, BOW> slots[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c)
          slots[c] = 0.f;
        #pragma unroll
        for (int c = 0; c < C; ++c)
        {
          slots[c] = out[c].template select<BOW, 1>(boh * BOW);
          slots[c].merge(0.f, !wMask);
        }
        history.storeBlock<BOW * 4>(0, h, w0, packHalf4(slots[0], slots[1], slots[2], slots[3]));
      }
    }

    oidn_inline void operator ()(const WorkGroupItem<2>& it) const SYCL_ESIMD_FUNCTION
    {
      const int h0 = it.getGlobalID<0>() * BOH;
      const int w0 = it.getGlobalID<1>() * BOW;
      if constexpr (toImage)
      {
        if (h0 >= dstImage.H || w0 >= dstImage.W)
          return;
      }
      else
      {
        if (h0 >= fine.H || w0 >= fineW)
          return;
      }
      const simd<int, BOW> w(w0, 1);
      const simd_mask<BOW> allTrue(1);

      // 1. Codes of the logits of the features, zero past the tensor. The filter tap codes are sign
      //    extended row by row for block-wide decode; the upsample and blend codes stay as bytes until
      //    after the fine filter so they cost minimal register pressure.
      std::array<simd<int, BOW * BOH>, N> tapCodes;
      std::array<simd<int8_t, BOW * BOH>, Feat::upsampleC> upCodes;
      simd<int8_t, BOW * BOH> blendCode;
      #pragma unroll
      for (int boh = 0; boh < BOH; ++boh)
      {
        if (h0 + boh < features.H)
        {
          std::array<simd<int8_t, BOW>, featLoadC> codes =
            features.gather<featLoadC>(h0 + boh, w, allTrue);

          #pragma unroll
          for (int n = 0; n < N; ++n)
            tapCodes[n].template select<BOW, 1>(boh * BOW) = simd<int, BOW>(codes[Feat::kernelBase + n]);
          if constexpr (blend)
          {
            #pragma unroll
            for (int u = 0; u < Feat::upsampleC; ++u)
              upCodes[u].template select<BOW, 1>(boh * BOW) = codes[Feat::upsampleBase + u];
            blendCode.template select<BOW, 1>(boh * BOW) = codes[Feat::blendBase];
          }
        }
        else
        {
          #pragma unroll
          for (int n = 0; n < N; ++n)
            tapCodes[n].template select<BOW, 1>(boh * BOW) = simd<int, BOW>(0);
          if constexpr (blend)
          {
            #pragma unroll
            for (int u = 0; u < Feat::upsampleC; ++u)
              upCodes[u].template select<BOW, 1>(boh * BOW) = simd<int8_t, BOW>(0);
            blendCode.template select<BOW, 1>(boh * BOW) = simd<int8_t, BOW>(0);
          }
        }
      }
      std::array<simd<float, BOW * BOH>, N> tapLogits;
      #pragma unroll
      for (int n = 0; n < N; ++n)
        tapLogits[n] = e3m4ToFloat(tapCodes[n]);
      std::array<simd<float, BOW * BOH>, N> taps = math::softmax(tapLogits);

      // 2. Filter the fine level, clamped to the edge. The blocks of all channels are loaded before
      //    the branches of the clamping, so that their loads overlap.
      vec_simd<C, float, BFH * BFW> blocks;
      #pragma unroll
      for (int c = 0; c < C; ++c)
      {
        // w0 is a multiple of BOW, so w0 - halo is odd for the 3x3 filter and even for the 5x5 one
        blocks[c] = simd<float, BFH * BFW>(fine.loadBlock2D<BFH, BFW, halo & 1>(c, h0 - halo, w0 - halo));
      }
      #pragma unroll
      for (int c = 0; c < C; ++c)
        clampToEdge<BFH, BFW, halo>(blocks[c], h0 - halo, w0 - halo, fine.H, fineW);

      vec_simd<C, float, BOW * BOH> out(0.f);
      #pragma unroll
      for (int kh = 0; kh < K; ++kh)
      {
        #pragma unroll
        for (int kw = 0; kw < K; ++kw)
        {
          #pragma unroll
          for (int boh = 0; boh < BOH; ++boh)
          {
            #pragma unroll
            for (int c = 0; c < C; ++c)
            {
              out[c].template select<BOW, 1>(boh * BOW) +=
                blocks[c].template select<BOW, 1>((boh + kh) * BFW + kw) *
                taps[kh * K + kw].template select<BOW, 1>(boh * BOW);
            }
          }
        }
      }

      // 3. Blend with the learned upsample of the coarse level
      if constexpr (blend)
      {
        std::array<simd<float, BOW * BOH>, Feat::upsampleC> upLogits;
        #pragma unroll
        for (int u = 0; u < Feat::upsampleC; ++u)
          upLogits[u] = e3m4ToFloat(simd<int, BOW * BOH>(upCodes[u]));
        std::array<simd<float, BOW * BOH>, Feat::upsampleC> upTaps = math::softmax(upLogits);
        const simd<float, BOW * BOH> blendWeight = math::sigmoid(e3m4ToFloat(simd<int, BOW * BOH>(blendCode)));

        #pragma unroll
        for (int c = 0; c < C; ++c)
          out[c] = out[c] + blendWeight * (upsample(c, h0, w0, upTaps) - out[c]);
      }

      // 4. Store. The levels are sanitized (see the input pyramid) and the weights are finite, so the
      //    output is finite as well, even when rounded to FP16.
      if constexpr (toImage)
      {
        // The history keeps the output before it is clamped to >= 0 and rounded
        if constexpr (storeHistory)
          storeHistoryRecords(h0, w0, out);

        // The output is clamped to >= 0 and rounded to FP16, the precision of the levels, also for an FP32
        // destination. This removes the rounding errors of the filter, which could otherwise push it out
        // of the range of its input: values in [0, 1] stay in [0, 1], and filtering equal values is exact.
        const simd_mask<BOW> wMask = w < dstImage.W;
        #pragma unroll
        for (int boh = 0; boh < BOH; ++boh)
        {
          if (h0 + boh >= dstImage.H)
            continue;
          vec_simd<C, half, BOW> v;
          #pragma unroll
          for (int c = 0; c < C; ++c)
            v[c] = simd<half, BOW>(max(simd<float, BOW>(out[c].template select<BOW, 1>(boh * BOW)), 0.f));
          dstImage.store(h0 + boh, w, v, wMask);
        }
      }
      else
      {
        #pragma unroll
        for (int c = 0; c < C; ++c)
          dst.storeBlock2D<BOH, BOW>(c, h0, w0, simd<half, BOW * BOH>(out[c]));
      }
    }
  };

  template<typename EngineT, int K, int C>
  class SYCLOutputFilter : public OutputFilter
  {
  public:
    SYCLOutputFilter(EngineT* engine, const OutputFilterDesc& desc)
      : OutputFilter(desc), engine(engine) {}

    Engine* getEngine() const override { return engine; }

    void submitKernels(const Ref<CancellationToken>& ct) override
    {
      check();

      using V = OutputFilterVariant;
      switch (variant)
      {
      case V::Coarsest: submitKernel<V::Coarsest>(); return;
      case V::Middle:   submitKernel<V::Middle>();   return;
      case V::Finest:
        dispatchImageStorage<EngineT>(dstImage->isTexture(), [&](auto storage)
        {
          // Only the 3x3 filter has a recurrence (see KPUNetFeatures)
          if (storeHistory)
          {
            if constexpr (K == 3)
              submitKernel<V::Finest, true, storage>();
            else
              throw std::invalid_argument("storing history requires a 3x3 kernel-prediction filter");
          }
          else
            submitKernel<V::Finest, false, storage>();
        });
        return;
      }
      throw std::logic_error("invalid output filter variant");
    }

  private:
    // variant and storeHistory are function template parameters on purpose: as class template
    // parameters, the inherited OutputFilterDesc members of the same names would hide them. Only the
    // finest level writes an image, so the other levels use buffer storage.
    template<OutputFilterVariant variant, bool storeHistory = false,
             ImageStorage storage = ImageStorage::Buffer>
    void submitKernel()
    {
      using Kernel = SYCLOutputFilterKernel<variant, K, C, storeHistory, storage>;
      if (featuresDesc.getPaddedC() < Kernel::featLoadC)
        throw std::invalid_argument("output filter features have fewer channels than gathered");
      // The tensor levels are stored as whole 2D blocks
      if (!Kernel::toImage && dstDesc.getPaddedW() % Kernel::BOW != 0)
        throw std::invalid_argument("output filter destination is not padded to the block width");

      Kernel kernel;
      kernel.fine     = *fine;
      kernel.features = *features;
      kernel.fineW    = fineDesc.getW();
      if constexpr (Kernel::blend)
      {
        kernel.coarse  = *coarse;
        kernel.coarseW = coarseDesc.getW();
      }
      if constexpr (Kernel::toImage)
        kernel.dstImage = *dstImage;
      else
        kernel.dst = *dst;
      if constexpr (storeHistory)
      {
        kernel.history = *history;
      }

      const int outH = Kernel::toImage ? dstImageDesc.getH() : fineDesc.getH();
      const int outW = Kernel::toImage ? dstImageDesc.getW() : fineDesc.getW();
      const int blockCountH = ceil_div(outH, Kernel::BOH);
      const int blockCountW = ceil_div(outW, Kernel::BOW);
      const WorkDim<2> groupSize = (blockCountH * blockCountW >= 2048) ? WorkDim<2>{4, 2} : WorkDim<2>{1, 1};
      const WorkDim<2> groupCount{ceil_div(blockCountH, groupSize[0]), ceil_div(blockCountW, groupSize[1])};
    #if defined(OIDN_ARCH_XEHPG)
      // The 5x5 filter does not fit the normal GRF of Xe-HPG, which is half as large
      if constexpr (K > 3)
        engine->submitESIMDKernelWithLargeGRF(groupCount, groupSize, kernel);
      else
    #endif
        engine->submitESIMDKernel(groupCount, groupSize, kernel);
    }

    EngineT* engine;
  };

  // The channel count of the image comes from the fine level, so that it is not a member of
  // OutputFilterDesc, which would hide the class template parameter of the same name
  template<typename EngineT, int K>
  Ref<OutputFilter> newSYCLOutputFilterK(EngineT* engine, const OutputFilterDesc& desc)
  {
    switch (int(desc.fineDesc.getC()))
    {
    case 1: return makeRef<SYCLOutputFilter<EngineT, K, 1>>(engine, desc);
    case 2: return makeRef<SYCLOutputFilter<EngineT, K, 2>>(engine, desc);
    case 3: return makeRef<SYCLOutputFilter<EngineT, K, 3>>(engine, desc);
    case 4: return makeRef<SYCLOutputFilter<EngineT, K, 4>>(engine, desc);
    }
    throw std::invalid_argument("unsupported number of filtered image channels: " +
                                std::to_string(desc.fineDesc.getC()));
  }

  template<typename EngineT>
  Ref<OutputFilter> newSYCLOutputFilter(EngineT* engine, const OutputFilterDesc& desc)
  {
    switch (desc.filterK)
    {
    case 3: return newSYCLOutputFilterK<EngineT, 3>(engine, desc);
    case 5: return newSYCLOutputFilterK<EngineT, 5>(engine, desc);
    }
    throw std::invalid_argument("unsupported kernel-prediction filter size: " +
                                std::to_string(desc.filterK));
  }

OIDN_ARCH_XE_NAMESPACE_END
OIDN_NAMESPACE_END
