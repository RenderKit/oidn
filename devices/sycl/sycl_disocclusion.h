// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/disocclusion.h"
#include "core/tensor_accessor.h"
#include "core/image_accessor.h"
#include "core/kpunet_model.h"
#include "sycl_ops.h"
#include "sycl_common.h"
#include <cfloat>

OIDN_NAMESPACE_BEGIN
OIDN_ARCH_XE_NAMESPACE_BEGIN

  // Dilated motion, disocclusion mask, and depth slope of the temporal filter at input resolution
  // (see core/disocclusion.h). A work-item processes a strip of BH rows x BW columns row by row,
  // keeping the input rows above, at and below the current one in registers, so a strip loads each
  // input row once:
  //   1. Dilation over the 3x3 neighborhood, clamped to the image: the motion of the closest pixel (the
  //      minimum depth, visiting the center first, then the neighbors in row-major order, keeping the
  //      earliest on ties), the minimum depth (stored as the previous depth of the next frame), and the
  //      minimum reprojected depth (depth + depth delta).
  //   2. Depth slope: relative difference of the center depth from the dilated depth, in [0, 1].
  //   3. Warp of the previous dilated depth with the dilated motion: a bilinear blend of the 2x2
  //      nearest taps, each 1 if its relative difference to the reprojected depth is below
  //      disoccThreshold, and 0 outside the image (disoccThreshold == 0 on frame 0 zeroes the mask).
  // The depth is linear, or hardware depth if hwDepth is set, which is converted to linear depth on
  // load. Non-positive, NaN, and infinite depths are mapped to FLT_MAX (sky).
  template<bool hwDepth, ImageStorage storage>
  struct SYCLDisocclusionKernel
  {
    static constexpr int BH = 16; // rows per work-item
    static constexpr int BW = 16; // columns per work-item

    ReadImageAccessor<storage> motionBack; // motion and depth delta (3 channels)
    ReadImageAccessor<storage> depth;      // linear or hardware depth (1 channel)
    TensorAccessor3D<DataType::Float32, TensorLayout::chw> dilatedDepthRead; // previous dilated depth

    TensorAccessor3D<DataType::Float16, TensorLayout::hwc> dilatedMotionDisoccSlope; // mx, my, disocc, slope
    TensorAccessor3D<DataType::Float32, TensorLayout::chw> dilatedDepthWrite;        // current dilated depth

    int srcH, srcW; // input resolution

    float jitterX, jitterY;           // jitter of the current frame
    float motionScaleX, motionScaleY; // scale of the motion vectors in the input image (0 on frame 0)
    float prevJitterX, prevJitterY;   // jitter of the previous frame
    float disoccThreshold;            // relative depth difference threshold (0 on frame 0)
    float depthM22, depthM32;         // hardware depth of the current frame (see linearDepth)

    static constexpr auto images =
      std::make_tuple(&SYCLDisocclusionKernel::motionBack, &SYCLDisocclusionKernel::depth);

    // Returns the linear depth (converting hardware depth: m32 / (hwDepth - m22)), with non-positive,
    // NaN, and infinite values replaced by FLT_MAX (sky)
    oidn_inline simd<float, BW + 2> linearDepth(simd<float, BW + 2> value) const SYCL_ESIMD_FUNCTION
    {
      if constexpr (hwDepth)
      {
        const simd_mask<BW + 2> invalid = !(value == value); // NaN
        value = depthM32 / (esimd::saturate<float>(value) - depthM22);
        value.merge(FLT_MAX, invalid);
      }
      value.merge(FLT_MAX, !((value > 0.f) & (value < FLT_MAX)));
      return value;
    }

    // Returns C channels (1, or 3 as ImageAccessor::load3) of row h of an image at the BW + 2 columns
    // w0 - 1 .. w0 + BW, clamped to the image
    template<int C = 3>
    oidn_inline vec_simd<C, float, BW + 2> loadRow(const ReadImageAccessor<storage>& image,
                                                   int h, int w0) const SYCL_ESIMD_FUNCTION
    {
      const simd_mask<BW> allTrue(1);
      const int hClamp = clampIndex(h, srcH);
      const simd<int, BW> w(w0, 1);

      // The columns of the work-item, with a block load if they are inside the image
      vec_simd<C, float, BW> center;
      if (w0 + BW <= srcW)
      {
        if constexpr (C == 3)
          center = image.load3(hClamp, w, allTrue);
        else
          center = image.template load<C>(hClamp, w, allTrue);
      }
      else
      {
        if constexpr (C == 3)
          center = image.gather3(hClamp, clampIndex(w, srcW), allTrue);
        else
          center = image.template gather<C>(hClamp, clampIndex(w, srcW), allTrue);
      }

      // The columns on both sides
      simd<int, BW> wSides = clampIndex(w0 + BW, srcW);
      wSides[0] = clampIndex(w0 - 1, srcW);
      vec_simd<C, float, BW> sides;
      if constexpr (C == 3)
        sides = image.gather3(hClamp, wSides, allTrue);
      else
        sides = image.template gather<C>(hClamp, wSides, allTrue);

      vec_simd<C, float, BW + 2> row;
      #pragma unroll
      for (int c = 0; c < C; ++c)
      {
        row[c][0] = sides[c][0];
        row[c].template select<BW, 1>(1) = center[c];
        row[c][BW + 1] = sides[c][1];
      }
      return row;
    }

    oidn_inline void operator ()(const WorkGroupItem<2>& it) const SYCL_ESIMD_FUNCTION
    {
      const int h0 = it.getGlobalID<0>() * BH;
      const int w0 = it.getGlobalID<1>() * BW;
      if (h0 >= srcH || w0 >= srcW)
        return;
      const simd<int, BW> w(w0, 1);
      const simd_mask<BW> allTrue(1);

      // 3x3 neighborhood (row and column offsets), the center first
      constexpr int neighbors[9][2] =
        {{0, 0}, {-1, -1}, {-1, 0}, {-1, 1}, {0, -1}, {0, 1}, {1, -1}, {1, 0}, {1, 1}};

      // Linear depth and motion of the input rows above, at and below the current one. The first two
      // iterations only load the rows above and at the first one.
      simd<float, BW + 2> depthRows[3];
      vec_simd<3, float, BW + 2> motionRows[3];

      for (int bh = -2; bh < BH; ++bh)
      {
        const int h = h0 + bh;
        if (h >= srcH)
          break;

        depthRows[0]  = depthRows[1];
        motionRows[0] = motionRows[1];
        depthRows[1]  = depthRows[2];
        motionRows[1] = motionRows[2];
        depthRows[2]  = linearDepth(loadRow<1>(depth, h + 1, w0)[0]);
        motionRows[2] = loadRow(motionBack, h + 1, w0);
        // Only the 2D motion is scaled (z is the depth delta). A NaN product (a NaN input or scale, or
        // an infinite input times a zero scale) means no motion; the rest is clamped to the FP16
        // storage range.
        motionRows[2].x = math::clamp(math::nan_to_zero(motionRows[2].x * motionScaleX), -HLF_MAX, HLF_MAX);
        motionRows[2].y = math::clamp(math::nan_to_zero(motionRows[2].y * motionScaleY), -HLF_MAX, HLF_MAX);
        motionRows[2].z = math::clamp(math::nan_to_zero(motionRows[2].z), -FLT_MAX, FLT_MAX);
        if (bh < 0)
          continue;

        // 1. Dilation over the 3x3 neighborhood
        simd<float, BW> rawDepth;        // center pixel depth
        simd<float, BW> dilatedDepth;    // minimum depth
        simd<float, BW> dilatedDepthCur; // minimum reprojected depth
        simd<float, BW> mx, my;          // motion of the closest pixel

        #pragma unroll
        for (int k = 0; k < 9; ++k)
        {
          const int row = 1 + neighbors[k][0];
          const int col = 1 + neighbors[k][1];
          const simd<float, BW> d    = depthRows[row].template select<BW, 1>(col);
          const simd<float, BW> mxk  = motionRows[row].x.template select<BW, 1>(col);
          const simd<float, BW> myk  = motionRows[row].y.template select<BW, 1>(col);
          const simd<float, BW> dCur = d + motionRows[row].z.template select<BW, 1>(col);

          if (k == 0)
          {
            rawDepth = dilatedDepth = d;
            dilatedDepthCur = dCur;
            mx = mxk;
            my = myk;
          }
          else
          {
            const simd_mask<BW> closer = d < dilatedDepth;
            dilatedDepth.merge(d, closer);
            mx.merge(mxk, closer);
            my.merge(myk, closer);
            dilatedDepthCur.merge(dCur, dCur < dilatedDepthCur);
          }
        }

        dilatedDepthCur = min(dilatedDepthCur, simd<float, BW>(FLT_MAX));

        // 2. Depth slope: relative difference of the center depth from the dilated depth, in [0, 1]
        const simd<float, BW> depthSlope = (rawDepth - dilatedDepth) / max(rawDepth, simd<float, BW>(FLT_MIN));

        // 3. Warp of the previous dilated depth, with pixel centers at integer coordinates
        const simd<float, BW> x = simd<float, BW>(w) + (mx + (prevJitterX - jitterX));
        const simd<float, BW> y = simd<float, BW>(h) + (my + (prevJitterY - jitterY));
        const simd<float, BW> xFloor = esimd::rndd<float>(x);
        const simd<float, BW> yFloor = esimd::rndd<float>(y);
        const simd<float, BW> fx = x - xFloor;
        const simd<float, BW> fy = y - yFloor;
        const simd<int, BW> x0 = simd<int, BW>(xFloor);
        const simd<int, BW> y0 = simd<int, BW>(yFloor);
        const simd<float, BW> wx[2] = {1.f - fx, fx};
        const simd<float, BW> wy[2] = {1.f - fy, fy};

        simd<float, BW> disocc = 0.f;
        #pragma unroll
        for (int iy = 0; iy < 2; ++iy)
        {
          #pragma unroll
          for (int ix = 0; ix < 2; ++ix)
          {
            const simd<int, BW> tx = x0 + ix;
            const simd<int, BW> ty = y0 + iy;
            const simd<float, BW> prev =
              dilatedDepthRead.gather(0, clampIndex(ty, srcH), clampIndex(tx, srcW), allTrue);

            // Strict < disoccThreshold is always false when disoccThreshold == 0 (frame 0)
            const simd<float, BW> q = (dilatedDepthCur - prev) / max(prev, simd<float, BW>(1e-7f));
            simd<float, BW> tap = 0.f;
            tap.merge(1.f, esimd::abs(q) < disoccThreshold);
            tap.merge(0.f, !((tx >= 0) & (tx < srcW) & (ty >= 0) & (ty < srcH)));

            disocc += tap * (wx[ix] * wy[iy]);
          }
        }
        disocc = max(disocc, simd<float, BW>(0.f));

        // Stores
        const simd<half, 4 * BW> pixels = packHalf4(mx, my, disocc, depthSlope);
        dilatedMotionDisoccSlope.storeBlock<4 * BW>(0, h, w0, pixels);
        dilatedDepthWrite.storeBlock<BW>(0, h, w0, dilatedDepth);
      }
    }
  };

  template<typename EngineT>
  class SYCLDisocclusion : public Disocclusion
  {
  public:
    SYCLDisocclusion(EngineT* engine, const DisocclusionDesc& desc)
      : Disocclusion(desc), engine(engine)
    {
      // The work-items store whole blocks of columns
      constexpr int BW = SYCLDisocclusionKernel<false, ImageStorage::Buffer>::BW;
      if (dilatedMotionDisoccSlopeDesc.getPaddedW() % BW != 0 || dilatedDepthDesc.getPaddedW() % BW != 0)
        throw std::invalid_argument("disocclusion outputs are not padded to the block width");
    }

    Engine* getEngine() const override { return engine; }

    void submitKernels(const Ref<CancellationToken>& ct) override
    {
      check();
      dispatchImageStorage<EngineT>(depth->isTexture(), [&](auto storage)
      {
        if (hwDepth)
          submitKernel<true, storage>();
        else
          submitKernel<false, storage>();
      });
    }

  private:
    template<bool hwDepth, ImageStorage storage>
    void submitKernel()
    {
      using Kernel = SYCLDisocclusionKernel<hwDepth, storage>;

      Kernel kernel;
      kernel.motionBack               = *motionBack;
      kernel.depth                    = *depth;
      kernel.dilatedDepthRead         = *dilatedDepthRead;
      kernel.dilatedMotionDisoccSlope = *dilatedMotionDisoccSlope;
      kernel.dilatedDepthWrite        = *dilatedDepthWrite;
      kernel.srcH                     = dilatedMotionDisoccSlope->getH();
      kernel.srcW                     = dilatedMotionDisoccSlope->getW();
      kernel.jitterX                  = jitterX;
      kernel.jitterY                  = jitterY;
      kernel.motionScaleX             = motionScaleX;
      kernel.motionScaleY             = motionScaleY;
      kernel.prevJitterX              = prevJitterX;
      kernel.prevJitterY              = prevJitterY;
      kernel.disoccThreshold          = disoccThreshold;

      // Non-inverted hardware depth is 1 - reverse-Z hardware depth (see ReverseZProjection)
      if constexpr (hwDepth)
      {
        const ReverseZProjection projection(nearZ, farZ);
        kernel.depthM22 = invertedDepth ? projection.m22 : 1.f - projection.m22;
        kernel.depthM32 = invertedDepth ? projection.m32 : -projection.m32;
      }
      else
      {
        kernel.depthM22 = 0.f;
        kernel.depthM32 = 0.f;
      }

    #if defined(OIDN_ARCH_XEHPG)
      const WorkDim<2> groupSize{1, 1};
    #else
      const WorkDim<2> groupSize{2, 4};
    #endif
      const WorkDim<2> groupCount{ceil_div(ceil_div(kernel.srcH, Kernel::BH), groupSize[0]),
                                  ceil_div(ceil_div(kernel.srcW, Kernel::BW), groupSize[1])};
      engine->submitESIMDKernel(groupCount, groupSize, kernel);
    }

    EngineT* engine;
  };

  template<typename EngineT>
  Ref<Disocclusion> newSYCLDisocclusion(EngineT* engine, const DisocclusionDesc& desc)
  {
    return makeRef<SYCLDisocclusion<EngineT>>(engine, desc);
  }

OIDN_ARCH_XE_NAMESPACE_END
OIDN_NAMESPACE_END
