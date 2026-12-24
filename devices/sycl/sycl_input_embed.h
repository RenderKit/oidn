// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/input_embed.h"
#include "core/image_accessor.h"
#include "core/tensor_accessor.h"
#include "core/kpunet_model.h"
#include "core/color.h"
#include "core/tile.h"
#include "sycl_ops.h"
#include "sycl_common.h"

OIDN_NAMESPACE_BEGIN
OIDN_ARCH_XE_NAMESPACE_BEGIN

  // Input embedding (see core/input_embed.h): assembles the fe_input channels of the pixels
  // (KPUNetInput), applies two 1x1 convolutions in FP16 with ReLU (IC -> MC -> OC channels), and
  // stores the result quantized and pixel-unshuffled into the half-resolution destination: channel
  // 4c + 2i + j of pixel (h, w) is channel c of the pixel (2h + i, 2w + j). The pixels outside the
  // tile have zero input.
  //
  // The spatial variant takes the input image, with the transfer function applied, and the optional
  // albedo and normal. The temporal variant takes the AOVs at the nearest pixel of the input
  // resolution (unjittered, clamped to the edge), the fractional source position, the disocclusion,
  // the depth slope, the motion speed (computed from the raw motion), and the previous output and
  // hidden state warped by the dilated motion, which it also stores for the pyramid. C is the channel
  // count of the image, which the recurrence carries (1-4).
  //
  // A work-item processes 2 rows x BIW columns of pixels, i.e. BOW destination pixels, in width blocks
  // of dpasRepeat columns: the fe_input channels of a block row are A matrices of the first convolution.
  template<int IC, int MC, int OC, int C, bool temporal, ImageStorage storage>
  struct SYCLInputEmbedKernel
  {
    // The convolutions run in FP16, the destination has the data type of the activations of the network
    static constexpr DataType dstType = DataType::UInt8;
    using DstTraits    = DPASTraits<dstType>;
    using WeightTraits = DPASTraits<DataType::Float16>;
    using DstT         = typename DstTraits::ActT;

    static constexpr int BIW = 16;      // columns of the rows (SIMD width)
    static constexpr int BOW = BIW / 2; // destination pixels

    static constexpr int BIC  = 16;            // input channels of a weight block
    static constexpr int BOC  = dpasExecWidth; // output channels of a weight block
    static constexpr int ICB  = IC / BIC;      // input channel blocks
    static constexpr int MICB = MC / BIC;      // intermediate channel blocks
    static constexpr int MIDB = BIC / BOC;     // output blocks of the first convolution per MICB block
    static constexpr int OCB  = OC / BOC;      // output channel blocks

    // Destination channels, in blocks of BC
    static constexpr int BC        = TensorIndexer<dstType, DstTraits::actLayout>::BC;
    static constexpr int unshufOC  = 4 * OC;
    static constexpr int unshufOCB = unshufOC / BC;

    static constexpr int WB = BIW / dpasRepeat; // width blocks of a row, of dpasRepeat pixels

    // fe_input channels: the temporal variant has the fixed layout of the recurrent model
    using In = KPUNetInput<temporal>;
    static_assert(!temporal || IC == round_up(In::C, BIC), "invalid fe_input channel count");
    static_assert(IC % BIC == 0 && MC % BIC == 0 && OC % BOC == 0 && BIC % BOC == 0,
                  "invalid convolution channel counts");
    static_assert(BIW % dpasRepeat == 0, "the rows must be whole width blocks");
    static_assert(unshufOC % BC == 0, "the destination channels must be whole blocks");

    // fe_input channels of a row: ICB blocks of BIW pixels x BIC channels
    using InputRow = std::array<simd<half, BIW * BIC>, ICB>;

    // DPAS operands: an A matrix of dpasRepeat pixels x BIC channels, a B matrix of BIC x BOC weights,
    // and an accumulator of dpasRepeat pixels x BOC channels
    using ActMat    = simd<half, dpasRepeat * BIC>;
    using WeightMat = simd<half, BIC * BOC>;
    using AccumMat  = simd<float, dpasRepeat * BOC>;

    ReadImageAccessor<storage> input;  // color, albedo or normal
    ReadImageAccessor<storage> albedo; // diffuse albedo in the temporal variant
    ReadImageAccessor<storage> normal;

    // Temporal variant only
    ReadImageAccessor<storage> specularAlbedo;
    ReadImageAccessor<storage> roughness;
    ReadImageAccessor<storage> motionBack; // raw backward motion (first 2 channels, for motion speed)
    float jitterX, jitterY;                // jitter (input pixels)
    float invScaleX, invScaleY;            // input/output resolution ratio
    float upscaleX, upscaleY;              // output/input resolution ratio
    float motionScaleX, motionScaleY;      // scale of the motion vectors (0 on frame 0)
    TensorAccessor3D<DataType::Float16, TensorLayout::hwc> dilatedMotionDisoccSlope; // input resolution
    // History tensors: previous output (padded to 4 channels) and hidden state, 4ch FP16 HWC each
    // (zero before the first frame)
    TensorAccessor3D<DataType::Float16, TensorLayout::hwc> historyOutput;
    TensorAccessor3D<DataType::Float16, TensorLayout::hwc> historyHidden;
    TensorAccessor3D<DataType::Float16, TensorLayout::chw> warpedPrevOutput; // C channels
    TensorAccessor3D<DataType::Float16, TensorLayout::hwc> warpedPrevHidden;

    TensorAccessor4D<WeightTraits::weightDataType, WeightTraits::weightLayout> weightA;
    TensorAccessor1D<DataType::Float32> biasA;
    TensorAccessor4D<WeightTraits::weightDataType, WeightTraits::weightLayout> weightB;
    TensorAccessor1D<DataType::Float32> biasB;
    TensorAccessor3D<dstType, DstTraits::actLayout> dst;
    Tile tile;
    TransferFunction transferFunc;
    ReadImageAccessor<storage> exposure; // 1x1, replaces the exposure of the transfer function if set
    bool hdr;
    bool snorm; // input image in [-1..1]

    static constexpr auto images =
      std::make_tuple(&SYCLInputEmbedKernel::input, &SYCLInputEmbedKernel::albedo,
                      &SYCLInputEmbedKernel::normal, &SYCLInputEmbedKernel::specularAlbedo,
                      &SYCLInputEmbedKernel::roughness, &SYCLInputEmbedKernel::motionBack,
                      &SYCLInputEmbedKernel::exposure);

    // Sets channel c of a planar [BIC][BIW] fe_input row, zero outside the mask
    static oidn_inline void setChannel(InputRow& x, int c, simd<float, BIW> value, simd_mask<BIW> mask)
    {
      value.merge(0.f, !mask);
      x[c / BIC].template select<BIW, 1>((c % BIC) * BIW) = simd<half, BIW>(value);
    }

    // Transposes width block wb (dpasRepeat = 8 pixels) of a planar [BIC][BIW] half block into
    // DPAS A-matrix layout [dpasRepeat][BIC] using stride-2 half and stride-4 uint32 moves
    static oidn_inline ActMat toActMat(simd<half, BIW * BIC>& planar, int wb)
    {
      static_assert(BIC == 16 && dpasRepeat == 8, "unsupported input embedding transpose geometry");
      simd<uint32_t, 8> s1[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k)
      {
        simd<half, 16> pair;
        pair.template select<8, 2>(0) = planar.template select<8, 1>((2 * k)     * BIW + wb * 8);
        pair.template select<8, 2>(1) = planar.template select<8, 1>((2 * k + 1) * BIW + wb * 8);
        s1[k] = pair.template bit_cast_view<uint32_t>();
      }
      simd<uint32_t, 64> out;
      #pragma unroll
      for (int p0 = 0; p0 < 8; p0 += 4)
      {
        simd<uint32_t, 16> lo, hi;
        #pragma unroll
        for (int d = 0; d < 4; ++d)
        {
          lo.template select<4, 4>(d) = s1[d].template select<4, 1>(p0);
          hi.template select<4, 4>(d) = s1[4 + d].template select<4, 1>(p0);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p)
        {
          out.template select<4, 1>(8 * (p0 + p))     = lo.template select<4, 1>(4 * p);
          out.template select<4, 1>(8 * (p0 + p) + 4) = hi.template select<4, 1>(4 * p);
        }
      }
      return out.template bit_cast_view<half>();
    }

    static oidn_inline InputRow transposeRow(InputRow& planar)
    {
      InputRow out;
      #pragma unroll
      for (int icb = 0; icb < ICB; ++icb)
      {
        #pragma unroll
        for (int wb = 0; wb < WB; ++wb)
          out[icb].template select<dpasRepeat * BIC, 1>(wb * dpasRepeat * BIC) = toActMat(planar[icb], wb);
      }
      return out;
    }

    template<int N>
    static oidn_inline void setChannels(InputRow& x, int c, vec_simd<N, float, BIW> value,
                                        simd_mask<BIW> mask)
    {
      #pragma unroll
      for (int i = 0; i < N; ++i)
        setChannel(x, c + i, value[i], mask);
    }

    oidn_inline float loadExposure() const
    {
      return exposure ? exposure.load1(0, 0) : transferFunc.getExposure();
    }

    // Returns the color scaled by the exposure, sanitized, mapped to [0..1] if signed, and
    // transfer-encoded
    oidn_inline vec3<simd<float, BIW>> encodeColor(vec3<simd<float, BIW>> value, float exposureScale) const
    {
      value = clamp(nan_to_zero(value * exposureScale), snorm ? -1.f : 0.f, hdr ? FLT_MAX : 1.f);
      if (snorm)
        value = value * 0.5f + 0.5f;
      return transferFunc.forward(value);
    }

    // Returns an AOV in [0..1] (albedo, roughness) sanitized
    static oidn_inline simd<float, BIW> encodeAlbedo(simd<float, BIW> value)
    {
      return clamp(math::nan_to_zero(value), 0.f, 1.f);
    }

    static oidn_inline vec3<simd<float, BIW>> encodeAlbedo(vec3<simd<float, BIW>> value)
    {
      return clamp(nan_to_zero(value), 0.f, 1.f);
    }

    // Returns the normal sanitized and mapped to [0..1]
    static oidn_inline vec3<simd<float, BIW>> encodeNormal(vec3<simd<float, BIW>> value)
    {
      return clamp(nan_to_zero(value), -1.f, 1.f) * 0.5f + 0.5f;
    }

    // Sets the channels resampled from row hSrc of the input resolution: the AOVs at the nearest pixel
    // of each column (unjittered, clamped to the edge), the fractional source column, the disocclusion,
    // the depth slope, and the motion speed. Returns the dilated motion at the source pixels.
    oidn_inline vec_simd<2, float, BIW> resample(InputRow& x, int hSrc, int w0, simd_mask<BIW> mask,
                                                 float exposureScale) const
    {
      const simd_mask<BIW> allTrue(1);
      const simd<float, BIW> wSrcF = (simd<float, BIW>(simd<int, BIW>(w0, 1)) + 0.5f) * invScaleX + jitterX;
      const simd<float, BIW> wSrcFloor = esimd::rndd<float>(wSrcF);
      const simd<int, BIW> wSrc = clampIndex(simd<int, BIW>(wSrcFloor), input.W);

      setChannels(x, In::colorBase,    encodeColor(input.gather3(hSrc, wSrc, mask), exposureScale), mask);
      setChannels(x, In::albedoBase,   encodeAlbedo(albedo.gather3(hSrc, wSrc, mask)), mask);
      setChannels(x, In::specularBase, encodeAlbedo(specularAlbedo.gather3(hSrc, wSrc, mask)), mask);
      setChannels(x, In::normalBase,   encodeNormal(normal.gather3(hSrc, wSrc, mask)), mask);
      setChannel(x, In::roughnessBase, encodeAlbedo(roughness.template gather<1>(hSrc, wSrc, mask)[0]), mask);
      setChannel(x, In::resampleCoordBase, wSrcF - wSrcFloor, mask);

      // Raw motion speed at output resolution
      const vec_simd<2, float, BIW> rawMotion = motionBack.template gather<2>(hSrc, wSrc, mask);
      const simd<float, BIW> rawMx = math::clamp(math::nan_to_zero(rawMotion.x * motionScaleX), -HLF_MAX, HLF_MAX);
      const simd<float, BIW> rawMy = math::clamp(math::nan_to_zero(rawMotion.y * motionScaleY), -HLF_MAX, HLF_MAX);
      const simd<float, BIW> speedX = rawMx * upscaleX;
      const simd<float, BIW> speedY = rawMy * upscaleY;
      const simd<float, BIW> speed = esimd::sqrt(speedX * speedX + speedY * speedY);
      setChannel(x, In::motionSpeedBase,     esimd::saturate<float>(speed), mask);
      setChannel(x, In::motionSpeedBase + 1, esimd::saturate<float>(speed * (1.f / 64.f)), mask);

      // Dilated motion, disocclusion and depth slope
      const std::array<simd<half, BIW>, 4> motion = dilatedMotionDisoccSlope.gather<4>(hSrc, wSrc, allTrue);
      setChannel(x, In::disocclusionBase, simd<float, BIW>(motion[2]), mask);
      setChannel(x, In::depthSlopeBase,   simd<float, BIW>(motion[3]), mask);
      return vec_simd<2, float, BIW>(simd<float, BIW>(motion[0]), simd<float, BIW>(motion[1]));
    }

    // Catmull-Rom weights of the 4 taps around fractional position t
    static oidn_inline std::array<simd<float, BIW>, 4> catmullRom(simd<float, BIW> t)
    {
      const simd<float, BIW> t2 = t * t;
      return {t  * (-0.5f + t * (1.0f - 0.5f * t)),
              1.0f + t2 * (-2.5f + 1.5f * t),
              t  * ( 0.5f + t * (2.0f - 1.5f * t)),
              t2 * (-0.5f + 0.5f * t)};
    }

    // Sets the channels of the previous output and hidden state at row hDst, warped from their
    // history tensors by the dilated motion with a 4x4 Catmull-Rom filter, clamped to the range of
    // the 2x2 taps around the position (deringing), and stores them for the pyramid.
    oidn_inline void warpHistory(InputRow& x, int hDst, int w0, simd_mask<BIW> mask,
                                 vec_simd<2, float, BIW> motion, float exposureScale) const
    {
      const simd_mask<BIW> allTrue(1);

      // Position in the previous frame
      const simd<float, BIW> wPrev = simd<float, BIW>(simd<int, BIW>(w0, 1)) + motion.x * upscaleX;
      const simd<float, BIW> hPrev = simd<float, BIW>(hDst) + motion.y * upscaleY;
      const simd<float, BIW> wPrevFloor = esimd::rndd<float>(wPrev);
      const simd<float, BIW> hPrevFloor = esimd::rndd<float>(hPrev);
      const simd<int, BIW> wFloor(wPrevFloor);
      const simd<int, BIW> hFloor(hPrevFloor);
      std::array<simd<float, BIW>, 4> wWeights = catmullRom(wPrev - wPrevFloor);
      std::array<simd<float, BIW>, 4> hWeights = catmullRom(hPrev - hPrevFloor);

      // Both history tensors share the same 4ch HWC FP16 geometry (8 B/px), so the tap offsets are
      // computed once relative to the tile
      const uint32_t* outPtr =
        reinterpret_cast<const uint32_t*>(&historyOutput(0, tile.hDstBegin, tile.wDstBegin));
      const uint32_t* hidPtr =
        reinterpret_cast<const uint32_t*>(&historyHidden(0, tile.hDstBegin, tile.wDstBegin));
      const uint32_t maxH = tile.H - 1, maxW = tile.W - 1;
      simd<uint32_t, BIW> wTaps[4], hTaps[4];
      simd_mask<BIW> wInside[4], hInside[4];
      #pragma unroll
      for (int k = 0; k < 4; ++k)
      {
        const simd<uint32_t, BIW> w(wFloor + (k - 1 - tile.wDstBegin));
        const simd<uint32_t, BIW> h(hFloor + (k - 1 - tile.hDstBegin));
        wInside[k] = w <= maxW;
        hInside[k] = h <= maxH;
        wTaps[k] = min(w, maxW) * historyOutput.wByteStride;
        hTaps[k] = min(h, maxH) * historyOutput.hByteStride;
        wWeights[k].merge(0.f, !wInside[k]);
        hWeights[k].merge(0.f, !hInside[k]);
      }

      // Warp output (0..C-1) and hidden (4..7) in one 4x4 pass so offsets and weights are shared
      constexpr int outputC = 4; // padded
      constexpr int hiddenC = In::prevHiddenC;
      constexpr int recordC = outputC + hiddenC;
      static_assert(hiddenC == 4 && recordC == 8, "unsupported history channel count");
      simd<float, BIW> sum[recordC], minValue[recordC], maxValue[recordC];
      #pragma unroll
      for (int i = 0; i < recordC; ++i)
        sum[i] = 0.f;

      #pragma unroll
      for (int kh = 0; kh < 4; ++kh)
      {
        #pragma unroll
        for (int kw = 0; kw < 4; ++kw)
        {
          const bool inner = (kh == 1 || kh == 2) && (kw == 1 || kw == 2);
          const simd<float, BIW> weight = wWeights[kw] * hWeights[kh];
          const simd<uint32_t, BIW> offsets = hTaps[kh] + wTaps[kw];
          const simd_mask<BIW> inside = wInside[kw] & hInside[kh];

          // Output channels
          simd<uint32_t, BIW * 2> recOut = inner
            ? lsc_gather<uint32_t, 2>(outPtr, offsets, inside, simd<uint32_t, BIW * 2>(0u))
            : lsc_gather<uint32_t, 2>(outPtr, offsets, allTrue);
          auto valOut = recOut.template bit_cast_view<half>();
          #pragma unroll
          for (int i = 0; i < C; ++i)
          {
            const simd<float, BIW> value = valOut.template select<BIW, 2>((i / 2) * 2 * BIW + (i % 2));
            sum[i] += value * weight;
            if (kh == 1 && kw == 1)
            {
              minValue[i] = value;
              maxValue[i] = value;
            }
            else if (inner)
            {
              minValue[i] = min(minValue[i], value);
              maxValue[i] = max(maxValue[i], value);
            }
          }

          // Hidden channels
          simd<uint32_t, BIW * 2> recHid = inner
            ? lsc_gather<uint32_t, 2>(hidPtr, offsets, inside, simd<uint32_t, BIW * 2>(0u))
            : lsc_gather<uint32_t, 2>(hidPtr, offsets, allTrue);
          auto valHid = recHid.template bit_cast_view<half>();
          #pragma unroll
          for (int i = 0; i < hiddenC; ++i)
          {
            const int idx = outputC + i;
            const simd<float, BIW> value = valHid.template select<BIW, 2>((i / 2) * 2 * BIW + (i % 2));
            sum[idx] += value * weight;
            if (kh == 1 && kw == 1)
            {
              minValue[idx] = value;
              maxValue[idx] = value;
            }
            else if (inner)
            {
              minValue[idx] = min(minValue[idx], value);
              maxValue[idx] = max(maxValue[idx], value);
            }
          }
        }
      }

      #pragma unroll
      for (int i = 0; i < recordC; ++i)
      {
        if (i < C || i >= outputC)
          sum[i] = min(max(sum[i], minValue[i]), maxValue[i]);
      }

      // The output has the C channels of the image, of which the network takes 3: the last one is
      // repeated if C < 3, the 4th one dropped
      #pragma unroll
      for (int c = 0; c < C; ++c)
        warpedPrevOutput.storeBlock<BIW>(c, hDst, w0, simd<half, BIW>(sum[c]));

      vec3<simd<float, BIW>> prevOutput(sum[0], sum[(C > 1) ? 1 : C - 1], sum[(C > 2) ? 2 : C - 1]);
      prevOutput = clamp(nan_to_zero(prevOutput * exposureScale), 0.f, hdr ? FLT_MAX : 1.f);
      setChannels(x, In::prevOutputBase, transferFunc.forward(prevOutput), mask);

      // The pyramid blends the same hidden state as the network takes
      const simd<half, BIW * hiddenC> prevHidden =
        packHalf4(sum[outputC + 0], sum[outputC + 1], sum[outputC + 2], sum[outputC + 3]);
      warpedPrevHidden.storeBlock<BIW * hiddenC>(0, hDst, w0, prevHidden);

      #pragma unroll
      for (int c = 0; c < hiddenC; ++c)
        setChannel(x, In::prevHiddenBase + c, sum[outputC + c], mask);
    }

    // Returns the fe_input row of the spatial variant at row hDst, which is zero outside the tile
    oidn_inline InputRow loadInputRow(int hDst, int w0, float exposureScale) const
    {
      InputRow x = {};
      const int h = hDst - tile.hDstBegin;
    #if defined(OIDN_ARCH_XEHPG)
      if (h >= 0 && h < tile.H && w0 < 2 * dst.W)
    #else
      if (h >= 0 && h < tile.H)
    #endif
      {
        const simd<int, BIW> w = simd<int, BIW>(w0, 1) - tile.wDstBegin;
        const simd_mask<BIW> mask = (w >= 0) & (w < tile.W);
        const int hSrc = h + tile.hSrcBegin;
        const simd<int, BIW> wSrc = w + tile.wSrcBegin;

        setChannels(x, In::colorBase, encodeColor(input.load3(hSrc, wSrc, mask), exposureScale), mask);
        if (albedo)
          setChannels(x, In::albedoBase, encodeAlbedo(albedo.load3(hSrc, wSrc, mask)), mask);
        if (normal)
          setChannels(x, In::normalBase, encodeNormal(normal.load3(hSrc, wSrc, mask)), mask);
      }
      return transposeRow(x);
    }

    // Returns the fe_input channels of the rows 2 * hh and 2 * hh + 1, which are zero outside the tile. In
    // the temporal variant, the resampled channels depend only on the source row, which the rows usually
    // share (always at 2x upscaling): the second row then reuses them from the first one.
    oidn_inline std::array<InputRow, 2> loadInputRows(int hh, int w0) const
    {
      const float exposureScale = loadExposure();
      std::array<InputRow, 2> x = {};
      if constexpr (temporal)
      {
        const simd<int, BIW> w = simd<int, BIW>(w0, 1) - tile.wDstBegin;
        const simd_mask<BIW> mask = (w >= 0) & (w < tile.W);
        vec_simd<2, float, BIW> motion;
        int hSrcPrev = -1;
        InputRow xi = {};

        #pragma nounroll
        for (int i = 0; i < 2; ++i)
        {
          const int hDst = 2 * hh + i;
          const int h = hDst - tile.hDstBegin;
        #if defined(OIDN_ARCH_XEHPG)
          if (h < 0 || h >= tile.H || w0 >= 2 * dst.W)
            continue;
        #else
          if (h < 0 || h >= tile.H)
            continue;
        #endif

          // Source row (unjittered, clamped to the edge)
          const float hSrcF = (float(hDst) + 0.5f) * invScaleY + jitterY;
          const float hSrcFloor = esimd::rndd<float>(simd<float, 1>(hSrcF))[0];
          const int hSrc = clampIndex(int(hSrcFloor), input.H);
          if (hSrc != hSrcPrev)
            motion = resample(xi, hSrc, w0, mask, exposureScale);
          hSrcPrev = hSrc;
          setChannel(xi, In::resampleCoordBase + 1, simd<float, BIW>(hSrcF - hSrcFloor), mask);
          warpHistory(xi, hDst, w0, mask, motion, exposureScale);
          const InputRow xt = transposeRow(xi);
          if (i == 0)
            x[0] = xt;
          else
            x[1] = xt;
        }
      }
      else
      {
        #pragma nounroll
        for (int i = 0; i < 2; ++i)
        {
          const InputRow xt = loadInputRow(2 * hh + i, w0, exposureScale);
          if (i == 0)
            x[0] = xt;
          else
            x[1] = xt;
        }
      }
      return x;
    }

    // Returns a * b + c
    static oidn_inline AccumMat mulAdd(ActMat a, WeightMat b, AccumMat c)
    {
      return xmx::dpas<dpasDepth, dpasRepeat, float>(c, b, a);
    }

    // Returns the ReLU of an accumulator, quantized: rounded to nearest even and saturated, which clamps
    // the negatives
    static oidn_inline simd<DstT, dpasRepeat * BOC> quantize(AccumMat accum)
    {
      return saturate<DstT>(rnde<float>(accum));
    }

    oidn_inline void operator ()(const WorkGroupItem<2>& it) const SYCL_ESIMD_FUNCTION
    {
      const int hh  = it.getGlobalID<0>();       // destination row
      const int wh0 = it.getGlobalID<1>() * BOW; // first destination column
    #if !defined(OIDN_ARCH_XEHPG)
      // On Xe-HPG, DPAS must stay outside thread-dependent branches so IGC keeps EU fusion enabled
      if (hh >= dst.H || wh0 >= dst.W)
        return;
    #endif
      const int w0  = 2 * wh0;                   // first column of the rows

      std::array<InputRow, 2> x = loadInputRows(hh, w0);

      // Destination pixels: channel 4c + 2i + j of pixel w is channel c of pixel 2w + j of row i
      simd<DstT, BOW * unshufOC> out;
      auto outView = out.template bit_cast_view<DstT, BOW, unshufOC>();

      // Width blocks of the two rows, whose DPAS share the weight blocks. The two convolutions are
      // interleaved: each BIC-channel block of the intermediate result is accumulated into all output
      // blocks and then dropped, so only the output accumulators stay live. The accumulators are seeded
      // with the bias.
      #pragma unroll
      for (int wb = 0; wb < WB; ++wb)
      {
        AccumMat accum[2][OCB];
        #pragma unroll
        for (int ocb = 0; ocb < OCB; ++ocb)
        {
          const AccumMat bias = biasB.loadBlock<BOC>(ocb * BOC).template replicate<dpasRepeat>();
          accum[0][ocb] = bias;
          accum[1][ocb] = bias;
        }

        // Unrolled, IGC would hoist the loads of all weight blocks out of the loop, which spills
        #pragma nounroll
        for (int micb = 0; micb < MICB; ++micb)
        {
          // Intermediate block: ReLU of MIDB output blocks of the first convolution
          ActMat mid[2];
          #pragma unroll
          for (int midb = 0; midb < MIDB; ++midb)
          {
            const int aocb = micb * MIDB + midb; // output block of the first convolution
            const AccumMat bias = biasA.loadBlock<BOC>(aocb * BOC).template replicate<dpasRepeat>();
            AccumMat accumA[2] = {bias, bias};
          #if !defined(OIDN_ARCH_XEHPG)
            const half* weightAPtr = reinterpret_cast<const half*>(weightA.ptr);
          #endif
            #pragma unroll
            for (int icb = 0; icb < ICB; ++icb)
            {
            #if defined(OIDN_ARCH_XEHPG)
              const WeightMat weight = weightA.loadBlock<BOC * BIC>(aocb * BOC, icb * BIC, 0, 0);
            #else
              const WeightMat weight =
                loadBlock<half, BOC * BIC>(weightAPtr + (aocb * ICB + icb) * (BOC * BIC));
            #endif
              #pragma unroll
              for (int r = 0; r < 2; ++r)
              {
                const ActMat a = x[r][icb].template select<dpasRepeat * BIC, 1>(wb * dpasRepeat * BIC);
                accumA[r] = mulAdd(a, weight, accumA[r]);
              }
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r)
            {
              mid[r].template bit_cast_view<half, dpasRepeat, BIC>()
                    .template select<dpasRepeat, 1, BOC, 1>(0, midb * BOC) =
                simd<half, dpasRepeat * BOC>(max(accumA[r], 0.f));
            }
          }

        #if !defined(OIDN_ARCH_XEHPG)
          const half* weightBPtr = reinterpret_cast<const half*>(weightB.ptr);
        #endif
          #pragma unroll
          for (int ocb = 0; ocb < OCB; ++ocb)
          {
          #if defined(OIDN_ARCH_XEHPG)
            const WeightMat weight = weightB.loadBlock<BOC * BIC>(ocb * BOC, micb * BIC, 0, 0);
          #else
            const WeightMat weight =
              loadBlock<half, BOC * BIC>(weightBPtr + (ocb * MICB + micb) * (BOC * BIC));
          #endif
            #pragma unroll
            for (int r = 0; r < 2; ++r)
              accum[r][ocb] = mulAdd(mid[r], weight, accum[r][ocb]);
          }
        }

        // Quantize and pixel-unshuffle into the dpasRepeat / 2 destination pixels of the block
        #pragma unroll
        for (int r = 0; r < 2; ++r)
        {
          #pragma unroll
          for (int ocb = 0; ocb < OCB; ++ocb)
          {
            simd<DstT, dpasRepeat * BOC> y = quantize(accum[r][ocb]);
            auto yView = y.template bit_cast_view<DstT, dpasRepeat, BOC>();
            #pragma unroll
            for (int j = 0; j < 2; ++j)
            {
              const int c = 4 * ocb * BOC + 2 * r + j; // first destination channel
              outView.template select<dpasRepeat / 2, 1, BOC, 4>(wb * dpasRepeat / 2, c) =
                yView.template select<dpasRepeat / 2, 2, BOC, 1>(j, 0);
            }
          }
        }
      }

    #if defined(OIDN_ARCH_XEHPG)
      if (hh >= dst.H || wh0 >= dst.W)
        return;
    #endif

      // Store the channel blocks
      #pragma unroll
      for (int ocb = 0; ocb < unshufOCB; ++ocb)
      {
        simd<DstT, BOW * BC> block;
        block.template bit_cast_view<DstT, BOW, BC>() = outView.template select<BOW, 1, BC, 1>(0, ocb * BC);
        dst.template storeBlock2D<1, BOW>(ocb * BC, hh, wh0, block);
      }
    }
  };

  template<typename EngineT>
  class SYCLInputEmbed : public InputEmbed
  {
    // Intermediate channels of the temporal variant, the only ones compiled
    static constexpr int temporalMC = 64;

  public:
    SYCLInputEmbed(EngineT* engine, const InputEmbedDesc& desc)
      : InputEmbed(engine, desc),
        engine(engine)
    {
      using DstTraits    = DPASTraits<DataType::UInt8>;
      using WeightTraits = DPASTraits<DataType::Float16>;
      for (const TensorDesc* w : {&weightADesc, &weightBDesc})
        if (w->layout != WeightTraits::weightLayout || w->dataType != WeightTraits::weightDataType)
          throw std::invalid_argument("unsupported input embedding conv_a/conv_b weight layout/data type");
      for (const TensorDesc* b : {&biasADesc, &biasBDesc})
        if (b->layout != TensorLayout::x || b->dataType != DataType::Float32)
          throw std::invalid_argument("unsupported input embedding conv_a/conv_b bias layout/data type");
      if (dstDesc.layout != DstTraits::actLayout || dstDesc.dataType != DataType::UInt8)
        throw std::invalid_argument("unsupported input embedding destination layout/data type");
      // Only the variants of the models are compiled: the temporal one has temporalMC intermediate and
      // 32 output channels, the spatial ones twice as many intermediate as their 16 or 32 output channels
      if (temporal)
      {
        if (weightADesc.getO() != temporalMC)
          throw std::invalid_argument("the temporal input embedding conv_a must have " +
                                      std::to_string(temporalMC) + " output channels");
        if (weightBDesc.getO() != 32)
          throw std::invalid_argument("the temporal input embedding conv_b must have 32 output channels");
        if (mainC < 1 || mainC > 4)
          throw std::invalid_argument("unsupported number of denoised image channels");
      }
      else
      {
        if (weightADesc.getO() != 2 * weightBDesc.getO())
          throw std::invalid_argument("input embedding conv_a must produce 2x conv_b");
        if (weightBDesc.getO() != 16 && weightBDesc.getO() != 32)
          throw std::invalid_argument("the spatial input embedding conv_b must have 16 or 32 "
                                      "output channels");
      }
    }

    Engine* getEngine() const override { return engine; }

    void submitKernels(const Ref<CancellationToken>& ct) override
    {
      check();
      dispatchImageStorage<EngineT>(getMainSrc()->isTexture(), [&](auto storage)
      {
        if (temporal)
        {
          // The recurrence carries the channels of the image
          switch (mainC)
          {
          case 1: submitKernel<SYCLInputEmbedKernel<32, temporalMC, 32, 1, true, storage>>(); return;
          case 2: submitKernel<SYCLInputEmbedKernel<32, temporalMC, 32, 2, true, storage>>(); return;
          case 3: submitKernel<SYCLInputEmbedKernel<32, temporalMC, 32, 3, true, storage>>(); return;
          case 4: submitKernel<SYCLInputEmbedKernel<32, temporalMC, 32, 4, true, storage>>(); return;
          }
        }
        else
        {
          switch (weightBDesc.getO())
          {
          case 16: submitKernel<SYCLInputEmbedKernel<16, 32, 16, 3, false, storage>>(); return;
          case 32: submitKernel<SYCLInputEmbedKernel<16, 64, 32, 3, false, storage>>(); return;
          }
        }
        throw std::logic_error("invalid input embedding variant");
      });
    }

  private:
    template<typename Kernel>
    void submitKernel()
    {
      Image nullImage;

      Kernel kernel;
      if (temporal)
      {
        kernel.input          = *color;
        kernel.albedo         = albedo         ? *albedo         : nullImage;
        kernel.normal         = normal         ? *normal         : nullImage;
        kernel.specularAlbedo = specularAlbedo ? *specularAlbedo : nullImage;
        kernel.roughness      = roughness      ? *roughness      : nullImage;
        kernel.motionBack     = motionBack     ? *motionBack     : nullImage;
        kernel.jitterX      = jitterX;
        kernel.jitterY      = jitterY;
        kernel.invScaleX    = invScaleX;
        kernel.invScaleY    = invScaleY;
        kernel.upscaleX     = 1.f / invScaleX;
        kernel.upscaleY     = 1.f / invScaleY;
        kernel.motionScaleX = motionScaleX;
        kernel.motionScaleY = motionScaleY;

        kernel.dilatedMotionDisoccSlope = *dilatedMotionDisoccSlope;
        kernel.historyOutput            = *historyOutput;
        kernel.historyHidden            = *historyHidden;
        kernel.warpedPrevOutput         = *warpedPrevOutput;
        kernel.warpedPrevHidden         = *warpedPrevHidden;
      }
      else
      {
        kernel.input  = *getMainSrc();
        kernel.albedo = (color && albedo) ? *albedo : nullImage;
        kernel.normal = (color && normal) ? *normal : nullImage;
      }

      kernel.weightA      = *weightA;
      kernel.biasA        = *biasA;
      kernel.weightB      = *weightB;
      kernel.biasB        = *biasB;
      kernel.dst          = *dst;
      kernel.tile         = tile;
      kernel.transferFunc = *transferFunc;
      kernel.exposure     = exposure ? *exposure : nullImage;
      kernel.hdr          = hdr;
      kernel.snorm        = snorm;

      // Even thread count per group also satisfies Xe-HPG EU fusion for DPAS
      const WorkDim<2> groupSize{1, 8};
      const WorkDim<2> groupCount{ceil_div(dst->getH(), groupSize[0]),
                                  ceil_div(dst->getW(), groupSize[1] * Kernel::BOW)};

    #if defined(OIDN_ARCH_XEHPG)
      // An Xe-HPG GRF is half as large, so neither variant fits the normal GRF: the temporal one
      // because of the warp of the history, the spatial one because of the accumulators and the
      // intermediate block of the convolutions. Large GRF costs neither of them anything measurable.
      engine->submitESIMDKernelWithLargeGRF(groupCount, groupSize, kernel);
    #else
      engine->submitESIMDKernel(groupCount, groupSize, kernel);
    #endif
    }

    EngineT* engine;
  };

  template<typename EngineT>
  Ref<InputEmbed> newSYCLInputEmbed(EngineT* engine, const InputEmbedDesc& desc)
  {
    return makeRef<SYCLInputEmbed<EngineT>>(engine, desc);
  }

OIDN_ARCH_XE_NAMESPACE_END
OIDN_NAMESPACE_END
