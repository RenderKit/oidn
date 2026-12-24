// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/input_pyramid.h"
#include "core/image_accessor.h"
#include "core/tensor_accessor.h"
#include "core/kpunet_model.h"
#include "sycl_ops.h"
#include "sycl_common.h"

OIDN_NAMESPACE_BEGIN
OIDN_ARCH_XE_NAMESPACE_BEGIN

  // Pyramid of the color image (see core/input_pyramid.h), in FP16: pyramid[0] is the color, or in
  // the temporal variant its learned resample to the output resolution blended with the warped
  // previous output, replicated into the padding from the nearest pixel of the logical image
  // (imageH x imageW), and pyramid[i + 1] = avg_pool2d(pyramid[i]). The color is sanitized where it is
  // read, so all levels are finite and within the half range. In the temporal variant, this kernel
  // also updates the recurrent hidden state in place using the shared history gate.
  //
  // A work-item processes a block of BH rows x BW columns of level 0 row by row, BC columns of a row
  // at a time. The rows of every level are stored as soon as they are complete, and the even rows
  // are kept in registers until the next row, which they are pooled with, so the levels are computed
  // in one pass without shared memory or barriers.
  //
  // Row r of the block completes row r / 2^l of level l if r % 2^l == 2^l - 1, which is an even row
  // of level l (kept for the next one) if r % 2^(l+1) == 2^l - 1, and an odd one (pooled into level
  // l + 1) otherwise: hence the row tests r % 2 == 0, r % 4 == 1, r % 8 == 3 and r % 16 == 7 below.
  template<int C, bool temporal, ImageStorage storage>
  struct SYCLInputPyramidKernel
  {
    static constexpr int BH = 16; // block rows: one row of level 4
    static constexpr int BW = 32; // block columns: 2 pixels of level 4, the smallest block store
    static constexpr int BC = 16; // columns of level 0 computed at a time (SIMD width)

    // Unrolling pairs of rows folds the even/odd row test, more would only grow the code. The temporal
    // resample of a row is too large to unroll.
    static constexpr int rowUnroll = temporal ? 1 : 2;

    // Logits of the hidden state, history gate, learned resample, and history blend (group B of the
    // split features of dec0), gathered rounded up to the channel alignment of the tensor
    using TemporalFeat = KPUNetFeatures<true, 3>;
    static constexpr int featLoadC = round_up(TemporalFeat::B, feConvDstCAlignment);

    ReadImageAccessor<storage> color; // low-res in the temporal variant
    TensorAccessor3D<DataType::Float16, TensorLayout::chw> pyramid[5];
    int imageH, imageW; // logical (unpadded) output size

    // Temporal variant only
    TensorAccessor3D<DataType::Int8, TensorLayout::hwc> features;
    float jitterX, jitterY;     // jitter (low-res pixels)
    float invScaleX, invScaleY; // low-res/high-res resolution ratio
    float accumScale;           // 0 on the first frame after a reset
    TensorAccessor3D<DataType::Float16, TensorLayout::chw> warpedPrevOutput; // from InputEmbed
    TensorAccessor3D<DataType::Float16, TensorLayout::hwc> warpedPrevHidden; // from InputEmbed
    TensorAccessor3D<DataType::Float16, TensorLayout::hwc> historyHidden;    // next frame hidden history

    static constexpr auto images = std::make_tuple(&SYCLInputPyramidKernel::color);

    // 2x2 average pool of two rows of W pixels, summed in FP32
    template<int W>
    static oidn_inline vec_simd<C, half, W / 2> pool(vec_simd<C, half, W> a, vec_simd<C, half, W> b)
    {
      vec_simd<C, half, W / 2> dst;
      #pragma unroll
      for (int c = 0; c < C; ++c)
      {
        const simd<float, W / 2> sum = simd<float, W / 2>(a[c].template select<W / 2, 2>(0))
                                     + simd<float, W / 2>(a[c].template select<W / 2, 2>(1))
                                     + simd<float, W / 2>(b[c].template select<W / 2, 2>(0))
                                     + simd<float, W / 2>(b[c].template select<W / 2, 2>(1));
        dst[c] = simd<half, W / 2>(sum * 0.25f);
      }
      return dst;
    }

    // Stores the row of W pixels at (h, w) of a level
    template<int level, int W>
    oidn_inline void storeRow(int h, int w, vec_simd<C, half, W> row) const SYCL_ESIMD_FUNCTION
    {
      #pragma unroll
      for (int c = 0; c < C; ++c)
        pyramid[level].storeBlock(c, h, w, row[c]);
    }

    // Returns the color sanitized to the range of the pyramid: NaN becomes 0, the rest is clamped to
    // [0, HLF_MAX]
    static oidn_inline vec_simd<C, float, BC> sanitizeColor(vec_simd<C, float, BC> value)
    {
      #pragma unroll
      for (int c = 0; c < C; ++c)
        value[c] = math::clamp(math::nan_to_zero(value[c]), 0.f, HLF_MAX);
      return value;
    }

    // Returns the BC pixels of level 0 at (hClamp, w0) from the color, sanitized and clamped to the
    // image edge
    oidn_inline vec_simd<C, half, BC> loadColor(int hClamp, int w0) const SYCL_ESIMD_FUNCTION
    {
      const simd_mask<BC> allTrue(1);
      const simd<int, BC> w(w0, 1);

      vec_simd<C, float, BC> v;
      if (w0 + BC <= imageW)
        v = color.template load<C>(hClamp, w, allTrue);
      else
        v = color.template gather<C>(hClamp, clampIndex(w, imageW), allTrue);
      v = sanitizeColor(v);

      vec_simd<C, half, BC> dst;
      #pragma unroll
      for (int c = 0; c < C; ++c)
        dst[c] = simd<half, BC>(v[c]);
      return dst;
    }

    static constexpr int resampleK = TemporalFeat::resampleK;
  #if defined(OIDN_ARCH_XEHPG)
    // On Xe-HPG, 2x2 threads cooperate per BH x BW tile (each processing one BC-wide strip of BH / 2
    // rows) in large GRF, keeping only one strip of the rolling color tap cache live per thread
    static constexpr bool cacheColorTaps = temporal;
    static constexpr int  groupTilesH    = 1;
    static constexpr int  groupTilesW    = 4;
    static constexpr int  tileSLMBytes   = 64; // 4 threads x 4 dwords (L3 1x2 per channel)
    static constexpr int  groupSLMBytes  = groupTilesH * groupTilesW * tileSLMBytes;
  #else
    static constexpr bool cacheColorTaps = temporal && (C <= 3);
  #endif
    using ColorTapRow = std::array<vec_simd<C, float, BC>, resampleK>;

    oidn_inline void loadColorTapRow(ColorTapRow& dst, int hSrcRow,
                                     const std::array<simd<int, BC>, resampleK>& wTaps) const
                                     SYCL_ESIMD_FUNCTION
    {
      const simd_mask<BC> allTrue(1);
      const int hTap = clampIndex(hSrcRow, color.H);
      #pragma unroll
      for (int kw = 0; kw < resampleK; ++kw)
        dst[kw] = color.template gather<C>(hTap, wTaps[kw], allTrue);
    }

    // Returns the taps of a row sanitized. The rows are sanitized only after the loads of all strips,
    // so that these overlap
    static oidn_inline ColorTapRow sanitizeColor(ColorTapRow taps)
    {
      #pragma unroll
      for (int kw = 0; kw < resampleK; ++kw)
        taps[kw] = sanitizeColor(taps[kw]);
      return taps;
    }

    // Returns the BC pixels of level 0 at (h, w0 + bc) resampled from the color and blended with the
    // warped previous output, clamped to the logical image edge (imageH x imageW). Also updates the
    // hidden state into historyHidden for pixels inside the logical image using the shared history gate.
    oidn_inline vec_simd<C, half, BC> resampleColor(int h, int hClamp, int w0,
                                                    const std::array<ColorTapRow, resampleK>* tapRows,
                                                    int bc) const SYCL_ESIMD_FUNCTION
    {
      constexpr int K = resampleK;
      const simd_mask<BC> allTrue(1);
      const simd<int, BC> wRaw(w0 + bc, 1);
      const simd<int, BC> w = (w0 + bc + BC <= imageW) ? wRaw : clampIndex(wRaw, imageW);

      const std::array<simd<int8_t, BC>, featLoadC> codes = features.gather<featLoadC>(hClamp, w, allTrue);
      const simd<float, BC> histGate =
        math::sigmoid(e3m4ToFloat(simd<int, BC>(codes[TemporalFeat::histGateBase])));

      // Update the hidden state for pixels inside the logical image (padded lanes are zeroed)
      if (h < imageH && w0 + bc < imageW)
      {
        constexpr int hiddenC = TemporalFeat::hiddenC;
        simd<int, BC * (hiddenC + 1)> hiddenCodes;
        #pragma unroll
        for (int i = 0; i < hiddenC; ++i)
          hiddenCodes.template select<BC, 1>(i * BC) = simd<int, BC>(codes[TemporalFeat::hiddenBase + i]);
        hiddenCodes.template select<BC, 1>(hiddenC * BC) =
          simd<int, BC>(codes[TemporalFeat::hiddenBlendBase]);
        simd<float, BC * (hiddenC + 1)> hiddenGates = math::sigmoid(e3m4ToFloat(hiddenCodes));
        const simd<float, BC> hiddenWeight =
          hiddenGates.template select<BC, 1>(hiddenC * BC) * histGate * accumScale;

        simd<half, BC * hiddenC> prevHidden = warpedPrevHidden.loadBlock<BC * hiddenC>(0, h, w0 + bc);
        const simd_mask<BC> insideW = wRaw < imageW;
        simd<half, 2 * BC> p01, p23;
        #pragma unroll
        for (int i = 0; i < hiddenC; ++i)
        {
          const simd<float, BC> hNew = hiddenGates.template select<BC, 1>(i * BC);
          const simd<float, BC> hPrev(prevHidden.template select<BC, hiddenC>(i).read());
          simd<float, BC> hVal = hNew + hiddenWeight * (hPrev - hNew);
          if (w0 + bc + BC > imageW)
            hVal.merge(0.f, !insideW);
          if (i < 2)
            p01.template select<BC, 2>(i) = simd<half, BC>(hVal);
          else
            p23.template select<BC, 2>(i - 2) = simd<half, BC>(hVal);
        }
        simd<uint32_t, 2 * BC> packed;
        packed.template select<BC, 2>(0) = p01.template bit_cast_view<uint32_t>();
        packed.template select<BC, 2>(1) = p23.template bit_cast_view<uint32_t>();
        historyHidden.storeBlock<BC * hiddenC>(0, h, w0 + bc, packed.template bit_cast_view<half>());
      }

      // Decode the resample taps and color history weight as one vector
      simd<int, BC * (K * K + 1)> resampleCodes;
      #pragma unroll
      for (int k = 0; k < K * K; ++k)
        resampleCodes.template select<BC, 1>(k * BC) = simd<int, BC>(codes[TemporalFeat::resampleBase + k]);
      resampleCodes.template select<BC, 1>(K * K * BC) = simd<int, BC>(codes[TemporalFeat::histWeightBase]);
      simd<float, BC * (K * K + 1)> resampleLogits = e3m4ToFloat(resampleCodes);

      std::array<simd<float, BC>, K * K> tapLogits;
      #pragma unroll
      for (int k = 0; k < K * K; ++k)
        tapLogits[k] = resampleLogits.template select<BC, 1>(k * BC);
      const std::array<simd<float, BC>, K * K> tapWeights = math::softmax(tapLogits);

      vec_simd<C, float, BC> v(0.f);
      if constexpr (cacheColorTaps)
      {
        #pragma unroll
        for (int kh = 0; kh < K; ++kh)
        {
          #pragma unroll
          for (int kw = 0; kw < K; ++kw)
          {
            #pragma unroll
            for (int c = 0; c < C; ++c)
              v[c] += (*tapRows)[kh][kw][c] * tapWeights[kh * K + kw];
          }
        }
      }
      else
      {
        const simd<float, BC> wSrc = (simd<float, BC>(w) + 0.5f) * invScaleX + jitterX;
        const simd<int, BC> wSrc0 = simd<int, BC>(esimd::rndd<float>(wSrc));
        const float hSrc = (float(hClamp) + 0.5f) * invScaleY + jitterY;
        const int hSrc0 = int(esimd::rndd<float>(simd<float, 1>(hSrc))[0]);
        #pragma unroll
        for (int kh = 0; kh < K; ++kh)
        {
          const int hTap = clampIndex(hSrc0 + (kh - K / 2), color.H);
          #pragma unroll
          for (int kw = 0; kw < K; ++kw)
          {
            const simd<int, BC> wTap = clampIndex(wSrc0 + (kw - K / 2), color.W);
            const vec_simd<C, float, BC> tap = sanitizeColor(color.template gather<C>(hTap, wTap, allTrue));
            #pragma unroll
            for (int c = 0; c < C; ++c)
              v[c] += tap[c] * tapWeights[kh * K + kw];
          }
        }
      }

      // The history weight is scaled by accumScale, which is 0 on the first frame after a reset,
      // where the warped previous output is zero and blending with it would darken the frame
      const simd<float, BC> histWeightLogit = resampleLogits.template select<BC, 1>(K * K * BC);
      const simd<float, BC> histWeight = math::sigmoid(histWeightLogit) * histGate * accumScale;
      vec_simd<C, half, BC> dst;
      #pragma unroll
      for (int c = 0; c < C; ++c)
      {
        simd<float, BC> prev;
        if (w0 + bc + BC <= imageW)
          prev = simd<float, BC>(warpedPrevOutput.loadBlock<BC>(c, hClamp, w0 + bc));
        else
          prev = simd<float, BC>(warpedPrevOutput.gather(c, simd<int, BC>(hClamp), w, allTrue));
        dst[c] = simd<half, BC>(v[c] + histWeight * (prev - v[c]));
      }
      return dst;
    }

    oidn_inline void operator ()(const WorkGroupItem<2>& it) const SYCL_ESIMD_FUNCTION
    {
    #if defined(OIDN_ARCH_XEHPG)
      slm_init<groupSLMBytes>();

      constexpr int subH = BH / 2;
      constexpr int subW = BW / 2;
      static_assert(subW == BC, "sub-block width must match SIMD width BC");

      const int gh    = it.getGlobalID<0>();
      const int gw    = it.getGlobalID<1>();
      const int th    = gh & 1; // 0..1 within the BH x BW tile
      const int tw    = gw & 1;
      const int tileH = (gh >> 1) * BH;
      const int tileW = (gw >> 1) * BW;
      const int h0    = tileH + th * subH;
      const int ws    = tileW + tw * subW;

      const int lTileH = it.getLocalID<0>() >> 1;
      const int lTileW = it.getLocalID<1>() >> 1;
      const uint32_t tileOffset = uint32_t((lTileH * groupTilesW + lTileW) * tileSLMBytes);

      const bool validTile = (tileH < pyramid[0].H && tileW < pyramid[0].W);
      if (validTile)
      {
        vec_simd<C, half, subW>     top0;
        vec_simd<C, half, subW / 2> top1;
        vec_simd<C, half, subW / 4> top2;

        std::array<simd<int, BC>, resampleK> wTaps;
        std::array<ColorTapRow, resampleK> tapRows;
        int hSrcCached = -0x3fffffff;
        if constexpr (cacheColorTaps)
        {
          const simd<int, BC> w = clampIndex(simd<int, BC>(ws, 1), imageW);
          const simd<float, BC> wSrc = (simd<float, BC>(w) + 0.5f) * invScaleX + jitterX;
          const simd<int, BC> wSrc0 = simd<int, BC>(esimd::rndd<float>(wSrc));
          #pragma unroll
          for (int kw = 0; kw < resampleK; ++kw)
            wTaps[kw] = clampIndex(wSrc0 + (kw - resampleK / 2), color.W);
        }

        #pragma unroll(rowUnroll)
        for (int r = 0; r < subH; ++r)
        {
          const int h = h0 + r;
          const int hClamp = clampIndex(h, imageH);

          if constexpr (cacheColorTaps)
          {
            const float hSrc = (float(hClamp) + 0.5f) * invScaleY + jitterY;
            const int hSrc0 = int(esimd::rndd<float>(simd<float, 1>(hSrc))[0]);
            const int step = hSrc0 - hSrcCached;
            const int loadCount = (step <= 0) ? 0 : ((step < resampleK) ? step : resampleK);
            #pragma nounroll
            for (int k = 0; k < loadCount; ++k)
            {
              const int rowSrc = hSrc0 + (resampleK / 2) - (loadCount - 1 - k);
              tapRows[0] = tapRows[1];
              tapRows[1] = tapRows[2];
              loadColorTapRow(tapRows[2], rowSrc, wTaps);
              tapRows[2] = sanitizeColor(tapRows[2]);
            }
            hSrcCached = hSrc0;
          }

          // Level 0
          vec_simd<C, half, subW> p0;
          if constexpr (temporal)
            p0 = resampleColor(h, hClamp, tileW, &tapRows, tw * BC);
          else
            p0 = loadColor(hClamp, ws);
          storeRow<0>(h, ws, p0);
          if (r % 2 == 0)
          {
            top0 = p0;
            continue;
          }

          // Level 1
          const vec_simd<C, half, subW / 2> p1 = pool<subW>(top0, p0);
          storeRow<1>(h / 2, ws / 2, p1);
          if (r % 4 == 1)
          {
            top1 = p1;
            continue;
          }

          // Level 2
          const vec_simd<C, half, subW / 4> p2 = pool<subW / 2>(top1, p1);
          storeRow<2>(h / 4, ws / 4, p2);
          if (r % 8 == 3)
          {
            top2 = p2;
            continue;
          }

          // Level 3: hand off the 2-pixel sub-row of each thread via SLM to combine into L3 and L4
          vec_simd<C, half, subW / 8> p3 = pool<subW / 4>(top2, p2);
          simd<uint32_t, 4> slmP3(0);
          #pragma unroll
          for (int c = 0; c < C; ++c)
            slmP3[c] = p3[c].template bit_cast_view<uint32_t>()[0];
          slm_block_store<uint32_t, 4>(tileOffset + uint32_t((th * 2 + tw) * 16), slmP3);
        }
      }
      barrier();

      if (validTile && tw == 0)
      {
        const simd<uint32_t, 8> row3 = slm_block_load<uint32_t, 8>(tileOffset + uint32_t(th * 32));
        vec_simd<C, half, BW / 8> l3;
        #pragma unroll
        for (int c = 0; c < C; ++c)
        {
          simd<uint32_t, 2> d;
          d[0] = row3[c];
          d[1] = row3[4 + c];
          l3[c] = d.template bit_cast_view<half>();
        }
        storeRow<3>(tileH / 8 + th, tileW / 8, l3);

        // Level 4
        if (th == 0)
        {
          const simd<uint32_t, 8> bot3 = slm_block_load<uint32_t, 8>(tileOffset + 32u);
          vec_simd<C, half, BW / 8> l3Bot;
          #pragma unroll
          for (int c = 0; c < C; ++c)
          {
            simd<uint32_t, 2> d;
            d[0] = bot3[c];
            d[1] = bot3[4 + c];
            l3Bot[c] = d.template bit_cast_view<half>();
          }
          storeRow<4>(tileH / 16, tileW / 16, pool<BW / 8>(l3, l3Bot));
        }
      }
    #else
      const int h0 = it.getGlobalID<0>() * BH;
      const int w0 = it.getGlobalID<1>() * BW;
      if (h0 >= pyramid[0].H || w0 >= pyramid[0].W)
        return;

      // Even rows of levels 0 to 3, kept for the next row
      vec_simd<C, half, BW>     top0;
      vec_simd<C, half, BW / 2> top1;
      vec_simd<C, half, BW / 4> top2;
      vec_simd<C, half, BW / 8> top3;

      // Rolling 3-row cache of low-res color taps reused across rows sharing the same source window
      constexpr int stripCount = BW / BC;
      std::array<simd<int, BC>, resampleK> wTaps[cacheColorTaps ? stripCount : 1];
      std::array<ColorTapRow, resampleK> tapRows[cacheColorTaps ? stripCount : 1];
      int hSrcCached = -0x3fffffff;
      if constexpr (cacheColorTaps)
      {
        #pragma unroll
        for (int s = 0; s < stripCount; ++s)
        {
          const simd<int, BC> w = clampIndex(simd<int, BC>(w0 + s * BC, 1), imageW);
          const simd<float, BC> wSrc = (simd<float, BC>(w) + 0.5f) * invScaleX + jitterX;
          const simd<int, BC> wSrc0 = simd<int, BC>(esimd::rndd<float>(wSrc));
          #pragma unroll
          for (int kw = 0; kw < resampleK; ++kw)
            wTaps[s][kw] = clampIndex(wSrc0 + (kw - resampleK / 2), color.W);
        }
      }

      #pragma unroll(rowUnroll)
      for (int r = 0; r < BH; ++r)
      {
        const int h = h0 + r;
        const int hClamp = clampIndex(h, imageH);

        if constexpr (cacheColorTaps)
        {
          const float hSrc = (float(hClamp) + 0.5f) * invScaleY + jitterY;
          const int hSrc0 = int(esimd::rndd<float>(simd<float, 1>(hSrc))[0]);
          const int step = hSrc0 - hSrcCached;
          const int loadCount = (step <= 0) ? 0 : ((step < resampleK) ? step : resampleK);
          #pragma nounroll
          for (int k = 0; k < loadCount; ++k)
          {
            const int rowSrc = hSrc0 + (resampleK / 2) - (loadCount - 1 - k);
            #pragma unroll
            for (int s = 0; s < stripCount; ++s)
            {
              tapRows[s][0] = tapRows[s][1];
              tapRows[s][1] = tapRows[s][2];
              loadColorTapRow(tapRows[s][2], rowSrc, wTaps[s]);
            }
            #pragma unroll
            for (int s = 0; s < stripCount; ++s)
              tapRows[s][2] = sanitizeColor(tapRows[s][2]);
          }
          hSrcCached = hSrc0;
        }

        // Level 0
        vec_simd<C, half, BW> p0;
        #pragma unroll
        for (int s = 0; s < stripCount; ++s)
        {
          const int bc = s * BC;
          vec_simd<C, half, BC> v;
          if constexpr (temporal)
            v = resampleColor(h, hClamp, w0, cacheColorTaps ? &tapRows[s] : nullptr, bc);
          else
            v = loadColor(hClamp, w0 + bc);
          #pragma unroll
          for (int c = 0; c < C; ++c)
            p0[c].template select<BC, 1>(bc) = v[c];
        }
        storeRow<0>(h, w0, p0);
        if (r % 2 == 0)
        {
          top0 = p0;
          continue;
        }

        // Level 1
        const vec_simd<C, half, BW / 2> p1 = pool<BW>(top0, p0);
        storeRow<1>(h / 2, w0 / 2, p1);
        if (r % 4 == 1)
        {
          top1 = p1;
          continue;
        }

        // Level 2
        const vec_simd<C, half, BW / 4> p2 = pool<BW / 2>(top1, p1);
        storeRow<2>(h / 4, w0 / 4, p2);
        if (r % 8 == 3)
        {
          top2 = p2;
          continue;
        }

        // Level 3
        const vec_simd<C, half, BW / 8> p3 = pool<BW / 4>(top2, p2);
        storeRow<3>(h / 8, w0 / 8, p3);
        if (r % 16 == 7)
        {
          top3 = p3;
          continue;
        }

        // Level 4
        storeRow<4>(h / 16, w0 / 16, pool<BW / 8>(top3, p3));
      }
    #endif
    }
  };

  template<typename EngineT, int C>
  class SYCLInputPyramid : public InputPyramid
  {
  public:
    SYCLInputPyramid(EngineT* engine, const InputPyramidDesc& desc)
      : InputPyramid(desc), engine(engine)
    {
      using Kernel = SYCLInputPyramidKernel<C, true, ImageStorage::Buffer>;

      // The blocks tile level 0 exactly and every level halves it, so all rows are stored inside the
      // levels without bounds checks
      if (pyramidDesc[0].getH() % Kernel::BH != 0 || pyramidDesc[0].getW() % Kernel::BW != 0)
        throw std::invalid_argument("input pyramid level 0 is not a whole number of blocks");
      for (int i = 1; i < 5; ++i)
      {
        if (pyramidDesc[i].getH() != pyramidDesc[0].getH() >> i ||
            pyramidDesc[i].getW() != pyramidDesc[0].getW() >> i)
          throw std::invalid_argument("input pyramid levels do not halve level 0");
      }

      if (temporal)
      {
        if (featuresDesc.getPaddedC() < Kernel::featLoadC)
          throw std::invalid_argument("input pyramid features have fewer channels than gathered");
        if (featuresDesc.getPaddedH() < pyramidDesc[0].getH() ||
            featuresDesc.getPaddedW() < pyramidDesc[0].getW())
          throw std::invalid_argument("input pyramid features are smaller than level 0");
      }
    }

    Engine* getEngine() const override { return engine; }

    void submitKernels(const Ref<CancellationToken>& ct) override
    {
      check();
      dispatchImageStorage<EngineT>(color->isTexture(), [&](auto storage)
      {
        if (temporal)
          submitKernel<true, storage>();
        else
          submitKernel<false, storage>();
      });
    }

  private:
    template<bool isTemporal, ImageStorage storage>
    void submitKernel()
    {
      using Kernel = SYCLInputPyramidKernel<C, isTemporal, storage>;

      Kernel kernel;
      kernel.color  = *color;
      kernel.imageH = imageH;
      kernel.imageW = imageW;
      for (int i = 0; i < 5; ++i)
        kernel.pyramid[i] = *pyramid[i];
      if constexpr (isTemporal)
      {
        kernel.features         = *features;
        kernel.jitterX          = jitterX;
        kernel.jitterY          = jitterY;
        kernel.invScaleX        = invScaleX;
        kernel.invScaleY        = invScaleY;
        kernel.accumScale       = accumScale;
        kernel.warpedPrevOutput = *warpedPrevOutput;
        kernel.warpedPrevHidden = *warpedPrevHidden;
        kernel.historyHidden    = *historyHidden;
      }

    #if defined(OIDN_ARCH_XEHPG)
      const WorkDim<2> groupSize{Kernel::groupTilesH * 2, Kernel::groupTilesW * 2};
      const WorkDim<2> groupCount{ceil_div(pyramid[0]->getH() / Kernel::BH, Kernel::groupTilesH),
                                  ceil_div(pyramid[0]->getW() / Kernel::BW, Kernel::groupTilesW)};
      engine->submitESIMDKernelWithLargeGRF(groupCount, groupSize, kernel);
    #else
      const WorkDim<2> groupSize{2, 4};
      const WorkDim<2> groupCount{ceil_div(pyramid[0]->getH() / Kernel::BH, groupSize[0]),
                                  ceil_div(pyramid[0]->getW() / Kernel::BW, groupSize[1])};
      engine->submitESIMDKernel(groupCount, groupSize, kernel);
    #endif
    }

    EngineT* engine;
  };

  // The channel count comes from the pyramid levels themselves, the same way the OutputFilter takes
  // it from the level it filters. The graph builds both from one source, so they always agree.
  template<typename EngineT>
  Ref<InputPyramid> newSYCLInputPyramid(EngineT* engine, const InputPyramidDesc& desc)
  {
    switch (int(desc.pyramidDesc[0].getC()))
    {
    case 1: return makeRef<SYCLInputPyramid<EngineT, 1>>(engine, desc);
    case 2: return makeRef<SYCLInputPyramid<EngineT, 2>>(engine, desc);
    case 3: return makeRef<SYCLInputPyramid<EngineT, 3>>(engine, desc);
    case 4: return makeRef<SYCLInputPyramid<EngineT, 4>>(engine, desc);
    }
    throw std::invalid_argument("unsupported number of pyramid channels: " +
                                std::to_string(desc.pyramidDesc[0].getC()));
  }

OIDN_ARCH_XE_NAMESPACE_END
OIDN_NAMESPACE_END
