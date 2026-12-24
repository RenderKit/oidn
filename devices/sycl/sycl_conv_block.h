// Copyright 2022 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sycl_ops.h"
#include "sycl_common.h"
#include "core/kpunet_model.h"

OIDN_NAMESPACE_BEGIN
OIDN_ARCH_XE_NAMESPACE_BEGIN

  // Largest number of output rows per work-item of a kernel with pointwise convolutions whose live state
  // fits the ~8 KB GRF budget without spilling (verified per arch in on-device IGC dumps). The kernel
  // first computes the spatial convolution of all OCB output channel blocks, keeping their quantized
  // output, then the expansion (to expdConvOCB blocks, if not 0), with projConv the projection back to
  // OCB blocks, and the feature convolution (to feConvOC raw channels), one output sub-block at a time:
  //   spatConv: the int32 accumulator of a block + the quantized output of all blocks + the input rows,
  //             plus the weight sub-blocks and the input row loaded ahead
  //   expdConv, projConv: the quantized input and output of all blocks of the convolution + the int32
  //             accumulator of one sub-block, plus its weights, the next ones loaded ahead, and its scale
  //             and bias (the residual of the projection keeps the output of the spatial convolution live
  //             through it, which fits the margin: verified spill-free on every architecture)
  //   feConv:   the quantized output of all blocks of the last convolution + the E3M4 output of all raw
  //             channels (the pixel shuffle needs them at once) + the int32 accumulator of one sub-block,
  //             plus its weights
  // With upAdd, the spatial convolution keeps the int32 accumulators of all blocks instead of their
  // quantized output, plus the input rows of a block with their KH - 1 halo rows.
  // Clamped to [1, 2]: 2 rows reuse the input best.
  constexpr int pwConvBOH(int OCB, int expdConvOCB, bool projConv, int feConvOC, bool largeGRF, bool upAdd)
  {
    const int BOW = 8;
    const int BIW = BOW + 2;
    const int BC  = 32; // one byte per channel: the budget is in bytes
  #if defined(OIDN_ARCH_XEHPG)
    const int BOC                = 8;
    const int spatConvWeightTile = (BC / BOC) * BOC * BC; // all sub-blocks of a tap are preloaded
    const int pwConvWeightTile   = BOC * BC;
    const int inRowAhead         = 0; // verified spill-free without it
  #else // Xe2 / Xe-HPC
    const int BOC                = 16;
    const int spatConvWeightTile = 2 * BOC * BC; // the sub-block in use and the one loaded ahead
    const int pwConvWeightTile   = BOC * BC;
    // The next input row, loaded ahead of the DPAS that consume it, and the header GRF of each of its
    // 64-byte 2D block loads
    const int inRowAhead         = 2 * BIW * BC;
  #endif
    // ~8 KB minus a margin for temporaries: the normal GRF of Xe2 and Xe-HPC, or the large one of Xe-HPG,
    // which always runs the kernel in large GRF; largeGRF selects the 16 KB large GRF of Xe2 and Xe-HPC
    const int budget  = (largeGRF ? 2 : 1) * 7936;
    const int reserve = 256;  // for the state that does not scale with the rows

    const int projConvOCB = projConv ? OCB : 0;
    // The feature convolution reads the output of the last convolution
    const int feConvICB   = (projConvOCB > 0) ? projConvOCB : ((expdConvOCB > 0) ? expdConvOCB : OCB);

    const int spatConvPerH = upAdd ? OCB * BC * BOW * 4 + BIW * BC
                                   : BC * BOW * 4 + OCB * BOW * BC + BIW * BC;
    // With upAdd, the halo rows (as many as halo columns), and the row of src and the 16-bit sum of the
    // row being computed
    const int upAddFixed   = upAdd ? (BIW - BOW) * BIW * BC + BIW * BC + BIW * BC * 2 : 0;
    const int spatConvBOH  = (budget - spatConvWeightTile - inRowAhead - upAddFixed - reserve) / spatConvPerH;
    const int feConvPerH   = feConvICB * BOW * BC + BOW * feConvOC + BOW * BOC * 4;
    const int feConvBOH    = (budget - pwConvWeightTile - reserve) / feConvPerH;

    int boh = (spatConvBOH < feConvBOH) ? spatConvBOH : feConvBOH;
    // The input and output blocks of the expansion and of the projection
    const int convCBs[2][2] = {{OCB, expdConvOCB}, {expdConvOCB, projConvOCB}};
    for (const auto& convCB : convCBs)
    {
      if (convCB[1] > 0)
      {
        const int convPerH = (convCB[0] + convCB[1]) * BOW * BC + BOW * BOC * 4;
        const int convBOH  = (budget - 2 * pwConvWeightTile - 2 * BOC * 4 - reserve) / convPerH;
        boh = (convBOH < boh) ? convBOH : boh;
      }
    }
  #if defined(OIDN_ARCH_XEHPG)
    // The 128-channel decoder block with the projection spills 1.1 KB at the 2 rows of the budget (verified)
    if (projConv && expdConvOCB >= 8 && feConvOC > 0)
      boh = 1;
  #endif
    return (boh < 1) ? 1 : ((boh > 2) ? 2 : boh);
  }

  // The weights, scale and bias of a convolution of the block
  struct SYCLConvParams
  {
    using Traits = DPASTraits<DataType::UInt8>;
    TensorAccessor4D<Traits::weightDataType, Traits::weightLayout> weight;
    TensorAccessor1D<DataType::Float32> scale;
    TensorAccessor1D<DataType::Float32> bias;
  };

  // The tensors of the optional parts of the block, as a chain of single bases of the kernel, each of
  // which is empty without its part (an empty base takes no space in the kernel arguments): the
  // upsampled source, those of the feature convolution, and those of the expansion and the projection
  template<bool hasUpSrc>
  struct SYCLConvBlockUpSrcTensors {};

  template<>
  struct SYCLConvBlockUpSrcTensors<true>
  {
    using Traits = DPASTraits<DataType::UInt8>;
    TensorAccessor3D<DataType::UInt8, Traits::actLayout> upSrc; // half the size
  };

  template<bool hasUpSrc, bool hasFeConv>
  struct SYCLConvBlockFeConvTensors : SYCLConvBlockUpSrcTensors<hasUpSrc> {};

  template<bool hasUpSrc>
  struct SYCLConvBlockFeConvTensors<hasUpSrc, true>
    : SYCLConvBlockUpSrcTensors<hasUpSrc>
  {
    SYCLConvParams feConv;
    TensorAccessor3D<DataType::Int8, TensorLayout::hwc> feConvDst;  // the first group with a split
    TensorAccessor3D<DataType::Int8, TensorLayout::hwc> feConvDstB; // the second group
  };

  template<bool hasUpSrc, bool hasFeConv, bool hasExpdConv, bool hasProjConv>
  struct SYCLConvBlockTensors : SYCLConvBlockFeConvTensors<hasUpSrc, hasFeConv> {};

  template<bool hasUpSrc, bool hasFeConv>
  struct SYCLConvBlockTensors<hasUpSrc, hasFeConv, true, false>
    : SYCLConvBlockFeConvTensors<hasUpSrc, hasFeConv>
  {
    SYCLConvParams expdConv;
  };

  template<bool hasUpSrc, bool hasFeConv>
  struct SYCLConvBlockTensors<hasUpSrc, hasFeConv, true, true>
    : SYCLConvBlockFeConvTensors<hasUpSrc, hasFeConv>
  {
    SYCLConvParams expdConv;
    SYCLConvParams projConv;
    float projConvResScale; // of the output of the spatial convolution, which the projection adds
  };

  // Block of the U-Net (see core/conv_block.h): convolutions of quantized activations, u8 activations
  // (Chw32c) x s8 weights, accumulated in int32, then scaled and biased per output channel in FP32,
  // rounded and saturated to the activation type.
  //   OCB:         the output channel blocks of the spatial convolution (3x3, ReLU) that a work-item
  //                computes
  //   expdConvOCB: the expansion: a pointwise convolution with ReLU of the quantized output of the
  //                spatial one to expdConvOCB channel blocks
  //   projConv:    the projection: a pointwise convolution of the expansion back to OCB channel blocks,
  //                which adds the output of the spatial convolution, scaled by projConvResScale, before
  //                its ReLU. The output of the block is that of the last of these convolutions; without
  //                the projection, the block has no output, only the features.
  //   feConvOC:    the feature head: a pointwise convolution of the last convolution to feConvOC raw
  //                channels (no activation, E3M4 HWC destination), followed by a 2x pixel shuffle. With
  //                feConvSplitA > 0, the shuffled channels are split into two destinations of
  //                feConvSplitA and feConvSplitB channels.
  //   pool:        the output is 2x2 max pooled
  //   upAdd:       the input is the saturated sum of upSrc, upsampled by 2x (nearest), and src (the same
  //                channels), which share the quantization scale of the sum
  //   TOCB:        the output channel blocks of a work-group tile, one per thread, or 1 (see below)
  //
  // A work-item computes BOH rows x BOW pixels of OCB output channel blocks: one block, selected by
  // its local ID, or all of them with pointwise convolutions, which read them. The input rows of a
  // channel block are a ring buffer: each kernel row loads one new row. With upAdd, all input rows of an
  // input channel block are computed once and accumulated into all output channel blocks.
  //
  // With TOCB > 1, the TOCB threads of a tile compute its pixels together, for the blocks of the coarse
  // levels, which have too few work-items to fill the GPU otherwise: thread t computes output channel
  // block t of the spatial convolution and of the projection, and 1/TOCB of the expansion and of the
  // feature head. They exchange the quantized blocks of each convolution through SLM.
  template<int OCB = 1, int expdConvOCB = 0, bool projConv = false, int feConvOC = 0,
           int feConvSplitA = 0, int feConvSplitB = 0, bool pool = false, bool upAdd = false, int TOCB = 1>
  struct SYCLConvBlockKernel : SYCLConvBlockTensors<upAdd, (feConvOC > 0), (expdConvOCB > 0), projConv>
  {
    static constexpr DataType actType = DataType::UInt8; // of the activations
    using Traits  = DPASTraits<actType>;
    using ActT    = typename Traits::ActT; // activations: the sources, the destination and the A operand
    using WeightT = typename Traits::WeightT;
    using AccumT  = typename Traits::AccumT;
    static constexpr TensorLayout actLayout      = Traits::actLayout;
    static constexpr TensorLayout weightLayout   = Traits::weightLayout;
    static constexpr DataType     weightDataType = Traits::weightDataType;

    static constexpr int KH = 3, KW = 3;           // kernel size of the spatial convolution
    static constexpr int PH = KH / 2, PW = KW / 2; // padding

    // BC = channels of a block of the activation layout
    static constexpr int BC   = TensorIndexer<actType, actLayout>::BC;
    static constexpr int BOC  = dpasExecWidth; // output channels of a DPAS
    static constexpr int BOCB = BC / BOC;      // DPAS output sub-blocks of a channel block

    static constexpr int OC         = OCB * BC;         // output channels of a work-item
    static constexpr int expdConvOC = expdConvOCB * BC; // channels of the expansion

    // What the block has, like the queries of the op
    static constexpr bool hasExpdConv = (expdConvOCB > 0);
    static constexpr bool hasProjConv = projConv;
    static constexpr bool hasFeConv   = (feConvOC > 0);
    static constexpr bool hasUpSrc    = upAdd;
    static constexpr bool hasDst      = (!hasExpdConv || hasProjConv); // the block has an output

    // With upAdd, the input rows are computed once for all output channel blocks, whose accumulators are
    // all live, except on Xe-HPG: its GRF, half as large, would leave 1 row, so the rows are computed for
    // each output channel block there, in the ring buffer of the other blocks.
  #if defined(OIDN_ARCH_XEHPG)
    static constexpr bool upAddPerBlock = upAdd;
  #else
    static constexpr bool upAddPerBlock = false;
  #endif
    static constexpr bool upAddRows = upAdd && !upAddPerBlock; // all input rows of a block are kept

    // Output rows: 4 (Xe-HPG, whose GRF is half as large, runs the kernel in large GRF; 6 rows spill
    // there). With pointwise convolutions, the largest count without spills. On Xe2 and Xe-HPC, a block
    // with an expansion whose rows do not fit the normal GRF runs 2 rows in large GRF: a pooled one needs
    // the pair of rows, and the others measured faster than 1 row in the normal GRF. With TOCB > 1, 2: a
    // thread keeps one channel block of each convolution, and the pair of rows reuses the input best.
  #if defined(OIDN_ARCH_XEHPG)
    static constexpr bool largeGRF = false; // the submission is always in large GRF
  #else
    static constexpr bool largeGRF =
      (TOCB == 1 && hasExpdConv && pwConvBOH(OCB, expdConvOCB, projConv, feConvOC, false, upAddRows) < 2);
  #endif
    static constexpr int BOH = (TOCB > 1) ? 2 : (hasFeConv || hasExpdConv)
                               ? pwConvBOH(OCB, expdConvOCB, projConv, feConvOC, largeGRF, upAddRows) : 4;
    static constexpr int BOW = dpasRepeat;   // output pixels of a row
    static constexpr int BIW = BOW + KW - 1; // input pixels of a row
    static constexpr int BIH = BOH + KH - 1; // input rows, all of which are kept with upAddRows

    // Threads of a work-group, at most
  #if defined(OIDN_ARCH_XE2)
    static constexpr int maxGroupSize = 8;
  #elif defined(OIDN_ARCH_XEHPC)
    static constexpr int maxGroupSize = 32;
  #else
    static constexpr int maxGroupSize = 16;
  #endif

    // The SLM of a tile, which its phases reuse: 1 KB per thread, the full occupancy of Xe-HPG in large GRF
    // (64 KB of SLM per Xe-core for 64 threads), for as many tiles as a work-group can have
    static constexpr int blockBytes    = BOH * BOW * BC * int(sizeof(ActT)); // a quantized channel block
    static constexpr int tileSLMBytes  = TOCB * 1024;
  #if defined(OIDN_ARCH_XEHPG)
    // Xe-HPG requires an even number of threads per group (EU fusion), capping tiles for odd TOCB
    static constexpr int maxGroupTiles =
      (TOCB % 2 != 0) ? (maxGroupSize / TOCB / 2 * 2) : (maxGroupSize / TOCB);
  #else
    static constexpr int maxGroupTiles = maxGroupSize / TOCB;
  #endif
    static constexpr int groupSLMBytes = maxGroupTiles * tileSLMBytes;

    static_assert(!pool || BOH % 2 == 0, "pooling needs whole pairs of rows");
    static_assert(!(pool && hasFeConv), "a pooled output and a feature head are not supported together");
    static_assert(OCB == 1 || hasFeConv || hasExpdConv,
                  "only pointwise convolutions need all channel blocks");
    static_assert(!hasExpdConv || hasFeConv || pool, "an expansion needs a feature head or a pooled output");
    static_assert(!pool || hasProjConv, "only the output of the projection can be pooled");
    static_assert(!hasProjConv || hasExpdConv, "the projection needs the expansion");
    static_assert(hasDst || hasFeConv, "an expansion without the projection needs a feature head");
    static_assert(!upAdd || hasFeConv, "only a block with a feature head can add an upsampled source");
    static_assert(!upAdd || hasExpdConv, "an added upsampled source needs the expansion");
    static_assert(TOCB == 1 || TOCB == OCB || (TOCB == 2 && OCB == 4 && BOH == 2 && upAdd),
                  "a tile splits all channel blocks, or 2 threads for a 128-channel decoder");
    static_assert(TOCB == 1 || !upAdd ||
                  (upAddPerBlock && (TOCB == OCB || (TOCB == 2 && OCB == 4 && BOH == 2))),
                  "a tile only supports an added upsampled source with upAddPerBlock");
    static_assert(expdConvOCB % TOCB == 0, "the threads of a tile must split the expansion evenly");
    static_assert(TOCB == 1 || (TOCB == 2 && upAdd) ||
                  ((OCB > expdConvOCB ? OCB : expdConvOCB) * blockBytes <= tileSLMBytes &&
                   feConvOC * BOH * BOW <= tileSLMBytes),
                  "a phase of a tile does not fit its SLM");

    using AccumRows = simd<AccumT, BOW * BOC>[BOH][BOCB];
    using InRows    = simd<ActT, BIW * BC>[BOH]; // ring buffer
    using UpAddRows = simd<ActT, BIW * BC>[BIH];
    using ActBlock  = simd<ActT, BOH * BOW * BC>; // quantized activations of a channel block

    // The features: raw channel k = feConvShuffleC * c + g of the feature convolution is feature c of
    // sub-pixel g = 2i + j of the 2x2 pixels a pixel is shuffled to (row i, column j), so a row of BOW
    // pixels is stored as 2 rows of 2 * BOW. The op pads the width of the E3M4 HWC destinations to whole
    // such rows, which are stored without bounds checks, and their pixels to feConvDstCAlignment channels.
    static constexpr int featC       = feConvOC / feConvShuffleC;
    static constexpr int featPaddedC = round_up(featC, feConvDstCAlignment);

    static constexpr bool hasFeConvSplit      = (feConvSplitA > 0);
    static constexpr int  feConvSplitAPaddedC = round_up(feConvSplitA, feConvDstCAlignment);
    static constexpr int  feConvSplitBPaddedC = round_up(feConvSplitB, feConvDstCAlignment);
    static_assert(feConvOC % BOC == 0, "the raw channels of the feature head must be whole DPAS sub-blocks");
    static_assert(feConvOC % feConvShuffleC == 0, "the pixel shuffle needs whole groups of raw channels");
    static_assert(feConvSplitA + feConvSplitB <= featC, "the split groups must be shuffled channels");
    static_assert(feConvSplitA == 0 || !hasDst, "only a block without an output can split its features");

    TensorAccessor3D<actType, actLayout> src;
    SYCLConvParams spatConv;
    TensorAccessor3D<actType, actLayout> dst; // pooled with pool

    static constexpr int weightElems = BOC * BC; // elements of a BC x BOC weight sub-block

    // The weight sub-blocks of the channel blocks of input channel i and output channel o, which
    // accumulateKernelRow consumes in the order they are stored ([KH][KW][BOCB]). On Xe2 and Xe-HPC
    // each sub-block is loaded one step ahead of the DPAS that consume it, into the other of two
    // slots, so that the DPAS do not wait for the load; the first one is loaded here.
    struct WeightStream
    {
    #if defined(OIDN_ARCH_XEHPG)
      const TensorAccessor4D<weightDataType, weightLayout>& weight;
      int o, i;

      oidn_inline WeightStream(const TensorAccessor4D<weightDataType, weightLayout>& weight, int o, int i)
        : weight(weight), o(o), i(i) {}
    #else
      const WeightT* ptr;
      simd<WeightT, weightElems> mats[2];

      oidn_inline WeightStream(const TensorAccessor4D<weightDataType, weightLayout>& weight, int o, int i)
        : ptr(&weight(o, i, 0, 0))
      {
        mats[0] = loadBlock<WeightT, weightElems>(ptr);
      }
    #endif
    };

    // Returns c + a x b of the u8 x s8 operands
    template<int M>
    static oidn_inline simd<AccumT, BOW * BOC> mulAdd(simd<ActT, M> a, simd<WeightT, weightElems> b,
                                                      simd<AccumT, BOW * BOC> c)
    {
      return xmx::dpas<dpasDepth, dpasRepeat, AccumT>(c, b, a);
    }

    // Accumulates kernel row kh: output row boh with input row boh + kh, which is in entry
    // (kh + boh) % N of the N input rows: a ring buffer of BOH rows, or all BOH + KH - 1
    template<int N>
    static oidn_inline void accumulateKernelRow(AccumRows& accumRows, simd<ActT, BIW * BC> (&inRows)[N],
                                                WeightStream& weights, int kh)
    {
    #if defined(OIDN_ARCH_XEHPG)
      const WeightT* weightPtr = &weights.weight(weights.o, weights.i, kh, 0);
    #endif

      #pragma unroll
      for (int kw = 0; kw < KW; ++kw)
      {
      #if defined(OIDN_ARCH_XEHPG)
        // All BOCB sub-blocks of the tap in one load, from one base pointer with compile-time offsets.
        // Advancing the pointer per sub-block costs an addc + mov + add3 chain each with the 64-bit
        // flat addressing of Xe-HPG, which dominated the DPAS loop (~4% on the A770). The live block
        // (1 KB) fits the large GRF. Not on Xe2 and Xe-HPC, where BOCB is smaller and the larger live
        // block costs normal-GRF occupancy (measured slower).
        simd<WeightT, BOCB * weightElems> weightAll =
          loadBlock<WeightT, BOCB * weightElems>(weightPtr + kw * BOCB * weightElems);
      #endif
        #pragma unroll
        for (int bocb = 0; bocb < BOCB; ++bocb)
        {
        #if defined(OIDN_ARCH_XEHPG)
          auto weightMat = weightAll.template select<weightElems, 1>(bocb * weightElems).read();
        #else
          // Load the next sub-block into the other slot, then use this one
          const int weightIndex = (kh * KW + kw) * BOCB + bocb;
          if (weightIndex + 1 < KH * KW * BOCB)
            weights.mats[(weightIndex + 1) % 2] =
              loadBlock<WeightT, weightElems>(weights.ptr + (weightIndex + 1) * weightElems);
          const simd<WeightT, weightElems>& weightMat = weights.mats[weightIndex % 2];
        #endif

          #pragma unroll
          for (int boh = 0; boh < BOH; ++boh)
          {
            auto inRow = inRows[(kh + boh) % N].template select<BOW * BC, 1>(kw * BC).read();
            accumRows[boh][bocb] = mulAdd(inRow, weightMat, accumRows[boh][bocb]);
          }
        }
      }
    }

    // Loads row h of src from column w into entry i of the N input rows (the ring buffer of BOH rows, or
    // all BOH + KH - 1), in place (see TensorAccessor3D::loadBlock2D); with upsample, of src upsampled
    // by 2x (nearest): the pixels of row h / 2 from column w / 2, each repeated twice, where alignW = w % 2
    template<bool upsample, int N>
    static oidn_inline void loadInputRow(simd<ActT, BIW * BC> (&inRows)[N], int i,
                                         const TensorAccessor3D<actType, actLayout>& src, int c, int h, int w)
    {
      if constexpr (upsample)
      {
        constexpr int alignW = PW % 2;
        constexpr int srcW   = BIW / 2 + alignW; // source pixels
        simd<ActT, srcW * BC> srcRow = src.template loadBlock2D<1, srcW>(c, h >> 1, w >> 1);
        #pragma unroll
        for (int biw = 0; biw < BIW; ++biw)
        {
          inRows[i].template select<BC, 1>(biw * BC) =
            srcRow.template select<BC, 1>((biw + alignW) / 2 * BC);
        }
      }
      else
        src.template loadBlock2D<1, BIW>(c, h, w, inRows, i);
    }

    // Accumulates the spatial convolution of blockCount consecutive output channel blocks from oc in one
    // pass over the input rows, with the ring buffer inRows
    template<int blockCount>
    oidn_inline void accumulate(AccumRows (&accumRows)[blockCount], InRows& inRows,
                                int oc, int oh, int ow) const
    {
      const int ih = oh - PH;
      const int iw = ow - PW;

      for (int c = 0; c < src.C; c += BC)
      {
      #if defined(OIDN_ARCH_XEHPG)
        if constexpr (upAddPerBlock && BOH == 2)
        {
          // oh is even (globalID * 2) and src.H is even (2 * upSrc.H), so ih + 1 = oh and ih + 2 = oh + 1
          // both map to upSrc row oh >> 1 and are always inside src: load and replicate it once
          loadUpAddRow(inRows, 0, c, ih, iw);
          simd<ActT, BIW * BC> sharedUpRow;
          #pragma unroll
          for (int kh = 0; kh < KH; ++kh)
          {
            const int r = kh + 1;
            if (kh == 0)
            {
              loadInputRow<true>(inRows, 1, this->upSrc, c, ih + 1, iw);
              sharedUpRow = inRows[1];
              simd<ActT, BIW * BC> srcRow = src.template loadBlock2D<1, BIW>(c, ih + 1, iw);
              simd<uint16_t, BIW * BC> sum = simd<uint16_t, BIW * BC>(sharedUpRow) +
                                             simd<uint16_t, BIW * BC>(srcRow);
              inRows[1] = saturate<ActT>(sum);
            }
            else if (kh == 1)
            {
              simd<ActT, BIW * BC> srcRow = src.template loadBlock2D<1, BIW>(c, ih + 2, iw);
              simd<uint16_t, BIW * BC> sum = simd<uint16_t, BIW * BC>(sharedUpRow) +
                                             simd<uint16_t, BIW * BC>(srcRow);
              inRows[0] = saturate<ActT>(sum);
            }
            else
              loadUpAddRow(inRows, r % BOH, c, ih + r, iw);

            #pragma unroll
            for (int b = 0; b < blockCount; ++b)
            {
              WeightStream weights(spatConv.weight, oc + b * BC, c);
              accumulateKernelRow(accumRows[b], inRows, weights, kh);
            }
          }
          continue;
        }
      #else
        static_assert(blockCount == 1, "multi-block accumulate is only used on Xe-HPG");
        WeightStream weights(spatConv.weight, oc, c);
      #endif

        // The first BOH - 1 rows
        if constexpr (upAddPerBlock)
        {
          #pragma unroll
          for (int r = 0; r < BOH - 1; ++r)
            loadUpAddRow(inRows, r, c, ih + r, iw);
        }
        else if constexpr (BOH > 1)
          src.template loadBlock2D<BOH - 1, BIW>(c, ih, iw, inRows);

        #pragma unroll
        for (int kh = 0; kh < KH; ++kh)
        {
          // The next row
          const int r = kh + BOH - 1;
          if constexpr (upAddPerBlock)
            loadUpAddRow(inRows, r % BOH, c, ih + r, iw);
          else
            loadInputRow<false>(inRows, r % BOH, src, c, ih + r, iw);

        #if defined(OIDN_ARCH_XEHPG)
          #pragma unroll
          for (int b = 0; b < blockCount; ++b)
          {
            WeightStream weights(spatConv.weight, oc + b * BC, c);
            accumulateKernelRow(accumRows[b], inRows, weights, kh);
          }
        #else
          accumulateKernelRow(accumRows[0], inRows, weights, kh);
        #endif
        }
      }
    }

    // With upAdd: loads row h of channel block c of the input from column w into entry i of the N input
    // rows: upSrc upsampled by 2x (nearest) plus src, saturated. Both are zero outside src, and so is the
    // sum (the padding of the convolution).
    template<int N>
    oidn_inline void loadUpAddRow(simd<ActT, BIW * BC> (&inRows)[N], int i, int c, int h, int w) const
    {
      loadInputRow<true>(inRows, i, this->upSrc, c, h, w);
      simd<ActT, BIW * BC> srcRow = src.template loadBlock2D<1, BIW>(c, h, w);
      simd<uint16_t, BIW * BC> sum = simd<uint16_t, BIW * BC>(inRows[i]) +
                                     simd<uint16_t, BIW * BC>(srcRow); // does not overflow
      inRows[i] = saturate<ActT>(sum);
    }

    // With upAddRows: computes all input rows of channel block c from row oh - PH and column ow - PW
    oidn_inline void computeUpAddRows(UpAddRows& inRows, int c, int oh, int ow) const
    {
      const int ih = oh - PH;
      const int iw = ow - PW;
      #pragma unroll
      for (int bih = 0; bih < BIH; ++bih)
        loadUpAddRow(inRows, bih, c, ih + bih, iw);
    }

    // With upAddRows: accumulates the spatial convolution of the input rows of channel block c into the
    // accumulators of all output channel blocks, unrolled at compile time (#pragma unroll may unroll a
    // loop over the blocks only partially, which breaks the arrays of simd)
    template<int... ocbs>
    oidn_inline void accumulateUpAdd(AccumRows (&accumRows)[OCB], UpAddRows& inRows, int c,
                                     std::integer_sequence<int, ocbs...>) const
    {
      (accumulateUpAddBlock<ocbs>(accumRows[ocbs], inRows, c), ...);
    }

    template<int ocb>
    oidn_inline void accumulateUpAddBlock(AccumRows& accumRows, UpAddRows& inRows, int c) const
    {
      WeightStream weights(spatConv.weight, ocb * BC, c);
      #pragma unroll
      for (int kh = 0; kh < KH; ++kh)
        accumulateKernelRow(accumRows, inRows, weights, kh);
    }

    // Returns the quantized output blocks of the accumulators of all output channel blocks, unrolled at
    // compile time
    template<int... ocbs>
    oidn_inline void quantizeBlocks(ActBlock (&out)[OCB], AccumRows (&accumRows)[OCB],
                                    std::integer_sequence<int, ocbs...>) const
    {
      ((out[ocbs] = quantizeBlock(accumRows[ocbs], spatConv.scale.template loadBlock<BC>(ocbs * BC),
                                  spatConv.bias.template loadBlock<BC>(ocbs * BC))), ...);
    }

    // Returns output row boh quantized: scaled and biased per channel, then rounded to nearest even and
    // saturated, which clamps the negatives (ReLU)
    static oidn_inline simd<ActT, BOW * BC> quantizeRow(AccumRows& accumRows, int boh,
                                                        const simd<float, BC>& scaleVec,
                                                        const simd<float, BC>& biasVec)
    {
      simd<float, BOW * BC> rowF;
      auto rowView = rowF.template bit_cast_view<float, BOW, BC>();
      #pragma unroll
      for (int bocb = 0; bocb < BOCB; ++bocb)
      {
        simd<float, BOW * BOC> accumF = accumRows[boh][bocb];
        rowView.template select<BOW, 1, BOC, 1>(0, bocb * BOC) = accumF;
      }

      rowF = rowF * scaleVec.template replicate<BOW>() + biasVec.template replicate<BOW>();
      return saturate<ActT>(rnde<float>(rowF));
    }

    // Returns the quantized output block of the accumulators of a channel block
    static oidn_inline ActBlock quantizeBlock(AccumRows& accumRows,
                                              const simd<float, BC>& scaleVec, const simd<float, BC>& biasVec)
    {
      ActBlock out;
      #pragma unroll
      for (int boh = 0; boh < BOH; ++boh)
      {
        out.template select<BOW * BC, 1>(boh * BOW * BC) = quantizeRow(accumRows, boh, scaleVec, biasVec);
      }
      return out;
    }

    // Stores the 2x2 max pool of the quantized output block of channel block oc
    oidn_inline void storePooled(ActBlock& block, int oc, int oh, int ow) const
    {
      #pragma unroll
      for (int boh = 0; boh < BOH; boh += 2)
      {
        if (oh + boh >= src.H) // the height before pooling
          break;

        const simd<ActT, BOW * BC> v = max(block.template select<BOW * BC, 1>(boh * BOW * BC).read(),
                                           block.template select<BOW * BC, 1>((boh + 1) * BOW * BC).read());
        const simd<ActT, BOW / 2 * BC> pooled = max(v.template replicate_vs_w<BOW / 2, BC * 2, BC>(0),
                                                    v.template replicate_vs_w<BOW / 2, BC * 2, BC>(BC));
        dst.template storeBlock2D<1, BOW / 2>(oc, (oh + boh) / 2, ow / 2, pooled);
      }
    }

    // Returns output channel block ocb of a pointwise (1x1) convolution with ReLU of the quantized blocks
    // of all ICB input channel blocks (rowCount rows each), quantized like the output of the spatial
    // convolution, with residual, after adding the block res scaled by resScale (in output units). Its
    // output sub-blocks are the outer loop, so only the int32 accumulators of one (or batchBOCB on Xe-HPG)
    // are live, and each weight sub-block is shared by all rows.
    template<int ICB, bool residual = false, int rowCount = BOH>
    static oidn_inline simd<ActT, rowCount * BOW * BC>
      pwConvBlock(simd<ActT, rowCount * BOW * BC> (&in)[ICB], int ocb, const SYCLConvParams& conv,
                  simd<ActT, rowCount * BOW * BC>* res = nullptr, float resScale = 0.f)
    {
      simd<ActT, rowCount * BOW * BC> out;
      auto outView = out.template bit_cast_view<ActT, rowCount * BOW, BC>();
    #if defined(OIDN_ARCH_XEHPG)
      // Batch batchBOCB output sub-blocks together with compile-time 1x1 weight offsets and wider
      // scale/bias loads to reduce Wa_18023229625 dummy DPAS, 64-bit address arithmetic and sends
      constexpr int batchBOCB = (TOCB > 1) ? BOCB : 2;
      static_assert(BOCB % batchBOCB == 0, "BOCB must be a multiple of batchBOCB");
      const WeightT* weightPtr = reinterpret_cast<const WeightT*>(conv.weight.ptr);
      #pragma unroll
      for (int bocb0 = 0; bocb0 < BOCB; bocb0 += batchBOCB)
      {
        simd<AccumT, BOW * BOC> accum[rowCount][batchBOCB] = {};
        #pragma unroll
        for (int icb = 0; icb < ICB; ++icb)
        {
          const int offset = ((ocb * ICB + icb) * BOCB + bocb0) * weightElems;
          simd<WeightT, batchBOCB * weightElems> weightGrp =
            loadBlock<WeightT, batchBOCB * weightElems>(weightPtr + offset);
          #pragma unroll
          for (int boh = 0; boh < rowCount; ++boh)
          {
            auto inRow = in[icb].template select<BOW * BC, 1>(boh * BOW * BC).read();
            #pragma unroll
            for (int b = 0; b < batchBOCB; ++b)
            {
              auto weightMat = weightGrp.template select<weightElems, 1>(b * weightElems).read();
              accum[boh][b] = mulAdd(inRow, weightMat, accum[boh][b]);
            }
          }
        }

        const simd<float, batchBOCB * BOC> scaleVec =
          conv.scale.template loadBlock<batchBOCB * BOC>(ocb * BC + bocb0 * BOC);
        const simd<float, batchBOCB * BOC> biasVec =
          conv.bias.template loadBlock<batchBOCB * BOC>(ocb * BC + bocb0 * BOC);
        #pragma unroll
        for (int boh = 0; boh < rowCount; ++boh)
        {
          simd<float, BOW * batchBOCB * BOC> rowF;
          auto rowView = rowF.template bit_cast_view<float, BOW, batchBOCB * BOC>();
          #pragma unroll
          for (int b = 0; b < batchBOCB; ++b)
          {
            simd<float, BOW * BOC> accumF = accum[boh][b];
            rowView.template select<BOW, 1, BOC, 1>(0, b * BOC) = accumF;
          }
          rowF = rowF * scaleVec.template replicate<BOW>() + biasVec.template replicate<BOW>();
          if constexpr (residual)
          {
            auto resView = res->template bit_cast_view<ActT, rowCount * BOW, BC>();
            simd<ActT, BOW * batchBOCB * BOC> resRow =
              resView.template select<BOW, 1, batchBOCB * BOC, 1>(boh * BOW, bocb0 * BOC).read();
            rowF += simd<float, BOW * batchBOCB * BOC>(resRow) * resScale;
          }
          simd<ActT, BOW * batchBOCB * BOC> row = saturate<ActT>(rnde<float>(rowF));
          outView.template select<BOW, 1, batchBOCB * BOC, 1>(boh * BOW, bocb0 * BOC) =
            row.template bit_cast_view<ActT, BOW, batchBOCB * BOC>();
        }
      }
    #else
      const WeightT* weightPtr = reinterpret_cast<const WeightT*>(conv.weight.ptr);
      #pragma unroll
      for (int bocb = 0; bocb < BOCB; ++bocb)
      {
        const int oc = ocb * BC + bocb * BOC;
        simd<AccumT, BOW * BOC> accum[rowCount] = {};
        #pragma unroll
        for (int icb = 0; icb < ICB; ++icb)
        {
          const int offset = ((ocb * ICB + icb) * BOCB + bocb) * weightElems;
          const simd<WeightT, weightElems> weightMat =
            loadBlock<WeightT, weightElems>(weightPtr + offset);
          #pragma unroll
          for (int boh = 0; boh < rowCount; ++boh)
          {
            auto inRow = in[icb].template select<BOW * BC, 1>(boh * BOW * BC).read();
            accum[boh] = mulAdd(inRow, weightMat, accum[boh]);
          }
        }

        const simd<float, BOC> scaleVec = conv.scale.template loadBlock<BOC>(oc);
        const simd<float, BOC> biasVec  = conv.bias.template loadBlock<BOC>(oc);
        #pragma unroll
        for (int boh = 0; boh < rowCount; ++boh)
        {
          simd<float, BOW * BOC> rowF = accum[boh];
          rowF = rowF * scaleVec.template replicate<BOW>() + biasVec.template replicate<BOW>();
          if constexpr (residual)
          {
            auto resView = res->template bit_cast_view<ActT, rowCount * BOW, BC>();
            simd<ActT, BOW * BOC> resRow =
              resView.template select<BOW, 1, BOC, 1>(boh * BOW, bocb * BOC).read();
            rowF += simd<float, BOW * BOC>(resRow) * resScale;
          }
          simd<ActT, BOW * BOC> row = saturate<ActT>(rnde<float>(rowF));
          outView.template select<BOW, 1, BOC, 1>(boh * BOW, bocb * BOC) =
            row.template bit_cast_view<ActT, BOW, BOC>();
        }
      }
    #endif
      return out;
    }

    // Accumulates output sub-block foc / BOC of the feature convolution of the quantized blocks of all ICB
    // input channel blocks into the int32 accumulators of its rows
    template<int ICB>
    oidn_inline void accumulateFeConv(simd<AccumT, BOW * BOC> (&feConvAccum)[BOH], ActBlock (&in)[ICB],
                                      int foc) const
    {
    #if !defined(OIDN_ARCH_XEHPG)
      const WeightT* weightPtr = reinterpret_cast<const WeightT*>(this->feConv.weight.ptr);
      const int ocb  = foc / BC;
      const int bocb = (foc % BC) / BOC;
    #endif
      #pragma unroll
      for (int icb = 0; icb < ICB; ++icb)
      {
      #if defined(OIDN_ARCH_XEHPG)
        // The sub-blocks of the weights are contiguous only within a channel block of their output
        // channels, so each is addressed through the accessor
        const simd<WeightT, weightElems> feConvWeightMat =
          this->feConv.weight.template loadBlock<weightElems>(foc, icb * BC, 0, 0);
      #else
        const int offset = ((ocb * ICB + icb) * BOCB + bocb) * weightElems;
        const simd<WeightT, weightElems> feConvWeightMat =
          loadBlock<WeightT, weightElems>(weightPtr + offset);
      #endif
        #pragma unroll
        for (int boh = 0; boh < BOH; ++boh)
        {
          auto inRow = in[icb].template select<BOW * BC, 1>(boh * BOW * BC).read();
          feConvAccum[boh] = mulAdd(inRow, feConvWeightMat, feConvAccum[boh]);
        }
      }
    }

    // Stores shuffled row i (0 or 1) of an output row, the E3M4 output of all its raw channels, to row fh
    // of the destinations: sub-pixel g = 2i + j takes the columns j, j + 2, ... A shuffled row is
    // contiguous in the HWC destination: one block store, with the padding channels zero.
    oidn_inline void storeFeConvRow(simd<int8_t, BOW * feConvOC>& feConvRow, int i, int fh, int ow) const
    {
      auto rawView = feConvRow.template bit_cast_view<int8_t, BOW, feConvOC>();
      if constexpr (hasFeConvSplit)
      {
        // The groups are the shuffled channels [0, feConvSplitA) and the feConvSplitB after them
        simd<int8_t, 2 * BOW * feConvSplitAPaddedC> rowA(0);
        simd<int8_t, 2 * BOW * feConvSplitBPaddedC> rowB(0);
        auto rowAView = rowA.template bit_cast_view<int8_t, 2 * BOW, feConvSplitAPaddedC>();
        auto rowBView = rowB.template bit_cast_view<int8_t, 2 * BOW, feConvSplitBPaddedC>();
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
          rowAView.template select<BOW, 2, feConvSplitA, 1>(j, 0) =
            rawView.template select<BOW, 1, feConvSplitA, feConvShuffleC>(0, 2 * i + j);
          rowBView.template select<BOW, 2, feConvSplitB, 1>(j, 0) =
            rawView.template select<BOW, 1, feConvSplitB, feConvShuffleC>(
              0, feConvShuffleC * feConvSplitA + 2 * i + j);
        }
        this->feConvDst.storeBlock(0, fh, 2 * ow, rowA);
        this->feConvDstB.storeBlock(0, fh, 2 * ow, rowB);
      }
      else
      {
        simd<int8_t, 2 * BOW * featPaddedC> row(0);
        auto rowView = row.template bit_cast_view<int8_t, 2 * BOW, featPaddedC>();
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
          rowView.template select<BOW, 2, featC, 1>(j, 0) =
            rawView.template select<BOW, 1, featC, feConvShuffleC>(0, 2 * i + j);
        }
        this->feConvDst.storeBlock(0, fh, 2 * ow, row);
      }
    }

    // Stores the feature convolution of the quantized blocks of all ICB input channel blocks (rowCount
    // rows each), pixel shuffled. Its output sub-blocks of BOC raw channels are the outer loop, so the
    // int32 accumulator of a sub-block is complete, and encoded as E3M4, after its loop over the channel
    // blocks: only one (or BOCB when rowCount == 1 on Xe-HPG) is live at a time. The scale and bias of
    // feConv include the smallest step of the E3M4 logits, which the encoding takes as its unit.
    template<int ICB, int rowCount = BOH>
    oidn_inline void storeFeConv(simd<ActT, rowCount * BOW * BC> (&in)[ICB], int oh, int ow) const
    {
      // The E3M4 output of each row: all raw channels, which the shuffled store reads with a stride of
      // feConvShuffleC
      simd<int8_t, BOW * feConvOC> feConvRows[rowCount];

    #if defined(OIDN_ARCH_XEHPG)
      if constexpr (rowCount == 1)
      {
        auto rowsView = feConvRows[0].template bit_cast_view<int8_t, BOW, feConvOC>();
        const WeightT* weightPtr = reinterpret_cast<const WeightT*>(this->feConv.weight.ptr);
        constexpr int fullEnd = feConvOC / BC * BC;
        #pragma unroll
        for (int foc = 0; foc < fullEnd; foc += BC)
        {
          const int ocb = foc / BC;
          simd<AccumT, BOW * BOC> feConvAccum[BOCB] = {};
          #pragma unroll
          for (int icb = 0; icb < ICB; ++icb)
          {
            const int offset = (ocb * ICB + icb) * BOCB * weightElems;
            simd<WeightT, BOCB * weightElems> weightGrp =
              loadBlock<WeightT, BOCB * weightElems>(weightPtr + offset);
            #pragma unroll
            for (int b = 0; b < BOCB; ++b)
            {
              auto weightMat = weightGrp.template select<weightElems, 1>(b * weightElems).read();
              feConvAccum[b] = mulAdd(in[icb], weightMat, feConvAccum[b]);
            }
          }

          const simd<float, BC> scaleVec = this->feConv.scale.template loadBlock<BC>(foc);
          const simd<float, BC> biasVec  = this->feConv.bias.template loadBlock<BC>(foc);
          simd<float, BOW * BC> rowF;
          auto rowFView = rowF.template bit_cast_view<float, BOW, BC>();
          #pragma unroll
          for (int b = 0; b < BOCB; ++b)
          {
            simd<float, BOW * BOC> accumF = feConvAccum[b];
            rowFView.template select<BOW, 1, BOC, 1>(0, b * BOC) = accumF;
          }
          rowF = rowF * scaleVec.template replicate<BOW>() + biasVec.template replicate<BOW>();
          simd<int8_t, BOW * BC> outSub = floatToE3M4(rowF);
          rowsView.template select<BOW, 1, BC, 1>(0, foc) =
            outSub.template bit_cast_view<int8_t, BOW, BC>();
        }
        #pragma unroll
        for (int foc = fullEnd; foc < feConvOC; foc += BOC)
        {
          const int ocb  = foc / BC;
          const int bocb = (foc % BC) / BOC;
          simd<AccumT, BOW * BOC> feConvAccum = {};
          #pragma unroll
          for (int icb = 0; icb < ICB; ++icb)
          {
            const int offset = ((ocb * ICB + icb) * BOCB + bocb) * weightElems;
            const simd<WeightT, weightElems> weightMat =
              loadBlock<WeightT, weightElems>(weightPtr + offset);
            feConvAccum = mulAdd(in[icb], weightMat, feConvAccum);
          }

          const simd<float, BOC> scaleVec = this->feConv.scale.template loadBlock<BOC>(foc);
          const simd<float, BOC> biasVec  = this->feConv.bias.template loadBlock<BOC>(foc);
          simd<float, BOW * BOC> rowF = feConvAccum;
          rowF = rowF * scaleVec.template replicate<BOW>() + biasVec.template replicate<BOW>();
          simd<int8_t, BOW * BOC> outSub = floatToE3M4(rowF);
          rowsView.template select<BOW, 1, BOC, 1>(0, foc) =
            outSub.template bit_cast_view<int8_t, BOW, BOC>();
        }
      }
      else
    #endif
      {
        #pragma unroll
        for (int foc = 0; foc < feConvOC; foc += BOC)
        {
          simd<AccumT, BOW * BOC> feConvAccum[BOH] = {};
          accumulateFeConv(feConvAccum, in, foc);

          const simd<float, BOC> feConvScaleVec = this->feConv.scale.template loadBlock<BOC>(foc);
          const simd<float, BOC> feConvBiasVec  = this->feConv.bias.template loadBlock<BOC>(foc);
          #pragma unroll
          for (int boh = 0; boh < BOH; ++boh)
          {
            simd<float, BOW * BOC> feConvRowF = feConvAccum[boh];
            feConvRowF = feConvRowF * feConvScaleVec.template replicate<BOW>() +
                         feConvBiasVec.template replicate<BOW>();
            simd<int8_t, BOW * BOC> feConvRow = floatToE3M4(feConvRowF);
            auto rowsView = feConvRows[boh].template bit_cast_view<int8_t, BOW, feConvOC>();
            auto rowView  = feConvRow.template bit_cast_view<int8_t, BOW, BOC>();
            rowsView.template select<BOW, 1, BOC, 1>(0, foc) = rowView;
          }
        }
      }

    #if defined(OIDN_ARCH_XEHPG)
      // The even group size of Xe-HPG may add a column of work-items past the padded width, whose
      // shuffled pixels would be past the rows of the destination: the block stores below are not
      // predicated, so they are skipped here
      if (2 * ow >= this->feConvDst.W)
        return;
    #endif

      // Each row of the block is shuffled to 2 rows of 2 * BOW pixels
      #pragma unroll
      for (int boh = 0; boh < rowCount; ++boh)
      {
        #pragma unroll
        for (int i = 0; i < 2; ++i)
        {
          const int fh = 2 * (oh + boh) + i;
          if (fh >= this->feConvDst.H)
            break;
          storeFeConvRow(feConvRows[boh], i, fh, ow);
        }
      }
    }

    // Stores / returns N bytes (a multiple of 64) at a byte offset in SLM
    template<typename T, int N>
    static oidn_inline void slmStore(uint32_t offset, simd<T, N> v)
    {
      static_assert(sizeof(T) == 1 && N % 64 == 0, "unsupported SLM block");
      auto words = v.template bit_cast_view<uint32_t>();
      if constexpr (N >= 256)
      {
        #pragma unroll
        for (int i = 0; i < N / 256; ++i)
          slm_block_store<uint32_t, 64>(offset + i * 256, words.template select<64, 1>(i * 64).read());
      }
      if constexpr (N % 256 != 0)
      {
        slm_block_store<uint32_t, N % 256 / 4>(offset + N / 256 * 256,
                                               words.template select<N % 256 / 4, 1>(N / 256 * 64).read());
      }
    }

    template<typename T, int N>
    static oidn_inline simd<T, N> slmLoad(uint32_t offset)
    {
      static_assert(sizeof(T) == 1 && N % 64 == 0, "unsupported SLM block");
      simd<uint32_t, N / 4> words;
      if constexpr (N >= 256)
      {
        #pragma unroll
        for (int i = 0; i < N / 256; ++i)
          words.template select<64, 1>(i * 64) = slm_block_load<uint32_t, 64>(offset + i * 256);
      }
      if constexpr (N % 256 != 0)
      {
        words.template select<N % 256 / 4, 1>(N / 256 * 64) =
          slm_block_load<uint32_t, N % 256 / 4>(offset + N / 256 * 256);
      }
      return words.template bit_cast_view<T>();
    }

    // Stores the feature convolution of a tile from its ICB input channel blocks at tileOffset in SLM:
    // the TOCB threads compute the output sub-blocks of raw channels, write their E3M4 rows to SLM over
    // the input, then store the shuffled rows t, t + TOCB, ... of the tile
    template<int ICB>
    oidn_inline void storeTileFeConv(int t, uint32_t tileOffset, int oh, int ow) const
    {
      {
        ActBlock in[ICB];
        #pragma unroll
        for (int icb = 0; icb < ICB; ++icb)
          in[icb] = slmLoad<ActT, blockBytes>(tileOffset + icb * blockBytes);
        barrier(); // all threads have read the input blocks, which the E3M4 rows overwrite

        // The E3M4 rows of sub-block foc / BOC are at foc * BOH * BOW
      #if defined(OIDN_ARCH_XEHPG)
        // Stride by TOCB * BOC and keep DPAS outside thread-dependent branches so IGC keeps EU fusion
        // enabled; inactive threads on a partial tail wave read the last valid sub-block and skip SLM
        #pragma unroll
        for (int f = 0; f < feConvOC; f += TOCB * BOC)
        {
          const int foc = f + t * BOC;
          const bool fullWave = (f + (TOCB - 1) * BOC < feConvOC);
          const int loadFoc = fullWave ? foc : min(foc, feConvOC - BOC);
          simd<AccumT, BOW * BOC> feConvAccum[BOH] = {};
          accumulateFeConv(feConvAccum, in, loadFoc);

          const simd<float, BOC> feConvScaleVec = this->feConv.scale.template loadBlock<BOC>(loadFoc);
          const simd<float, BOC> feConvBiasVec  = this->feConv.bias.template loadBlock<BOC>(loadFoc);
          if (fullWave || foc < feConvOC)
          {
            #pragma unroll
            for (int boh = 0; boh < BOH; ++boh)
            {
              simd<float, BOW * BOC> feConvRowF = feConvAccum[boh];
              feConvRowF = feConvRowF * feConvScaleVec.template replicate<BOW>() +
                           feConvBiasVec.template replicate<BOW>();
              slmStore(tileOffset + (foc * BOH + boh * BOC) * BOW, floatToE3M4(feConvRowF));
            }
          }
        }
      #else
        constexpr int threadFeConvOC = round_up(ceil_div(feConvOC, TOCB), BOC);
        #pragma unroll
        for (int f = 0; f < threadFeConvOC; f += BOC)
        {
          const int foc = t * threadFeConvOC + f;
          if (foc < feConvOC)
          {
            simd<AccumT, BOW * BOC> feConvAccum[BOH] = {};
            accumulateFeConv(feConvAccum, in, foc);

            const simd<float, BOC> feConvScaleVec = this->feConv.scale.template loadBlock<BOC>(foc);
            const simd<float, BOC> feConvBiasVec  = this->feConv.bias.template loadBlock<BOC>(foc);
            #pragma unroll
            for (int boh = 0; boh < BOH; ++boh)
            {
              simd<float, BOW * BOC> feConvRowF = feConvAccum[boh];
              feConvRowF = feConvRowF * feConvScaleVec.template replicate<BOW>() +
                           feConvBiasVec.template replicate<BOW>();
              slmStore(tileOffset + (foc * BOH + boh * BOC) * BOW, floatToE3M4(feConvRowF));
            }
          }
        }
      #endif
      }
      barrier();

    #if defined(OIDN_ARCH_XEHPG)
      // See storeFeConv
      if (2 * ow >= this->feConvDst.W)
        return;
    #endif

      // Shuffled row r = 2 * boh + i of the tile is shuffled row i of output row boh
      #pragma unroll
      for (int r0 = 0; r0 < 2 * BOH; r0 += TOCB)
      {
        const int r  = r0 + t;
        const int fh = 2 * oh + r;
        if (r < 2 * BOH && fh < this->feConvDst.H)
        {
          simd<int8_t, BOW * feConvOC> feConvRow;
          auto rowView = feConvRow.template bit_cast_view<int8_t, BOW, feConvOC>();
          #pragma unroll
          for (int foc = 0; foc < feConvOC; foc += BOC)
          {
            simd<int8_t, BOW * BOC> feConvOut =
              slmLoad<int8_t, BOW * BOC>(tileOffset + (foc * BOH + r / 2 * BOC) * BOW);
            rowView.template select<BOW, 1, BOC, 1>(0, foc) =
              feConvOut.template bit_cast_view<int8_t, BOW, BOC>();
          }
          storeFeConvRow(feConvRow, r % 2, fh, ow);
        }
      }
    }

  #if defined(OIDN_ARCH_XEHPG)
    // Computes a 2-thread cooperative tile for 128-channel decoders (OCB = 4, expdConvOCB = 8, BOH = 2,
    // TOCB = 2): each thread runs a 2-block spatial pass, exchanges the spatial blocks via the 2 KB tile
    // SLM, computes half the expansion blocks, exchanges the peer's single row of expansion blocks (1 KB
    // each), and finishes projection and feature head on its own row oh + t (3 barriers total)
    oidn_inline void computeTile2Dec(const WorkGroupItem<3>& it) const
    {
      slm_init<groupSLMBytes>();
      const int t    = it.getLocalID<0>();
      const int oh   = it.getGlobalID<1>() * BOH;
      const int ow   = it.getGlobalID<2>() * BOW;
      const int tile = it.getLocalID<1>() * it.getLocalSize<2>() + it.getLocalID<2>();
      const uint32_t tileOffset = tile * tileSLMBytes;
      constexpr int rowBytes = BOW * BC * int(sizeof(ActT));

      {
        const int oc = t * 2 * BC;
        AccumRows accumRows[2] = {};
        InRows inRows;
        accumulate(accumRows, inRows, oc, oh, ow);

        #pragma unroll
        for (int b = 0; b < 2; ++b)
        {
          const simd<float, BC> scaleVec = spatConv.scale.loadBlock<BC>(oc + b * BC);
          const simd<float, BC> biasVec  = spatConv.bias.loadBlock<BC>(oc + b * BC);
          slmStore(tileOffset + (t * 2 + b) * blockBytes,
                   quantizeBlock(accumRows[b], scaleVec, biasVec));
        }
      }
      barrier();

      simd<ActT, BOW * BC> spatRowSelf[OCB];
      ActBlock expdHalf[expdConvOCB / 2];
      {
        ActBlock spatIn[OCB];
        #pragma unroll
        for (int ocb = 0; ocb < OCB; ++ocb)
          spatIn[ocb] = slmLoad<ActT, blockBytes>(tileOffset + ocb * blockBytes);
        if constexpr (hasProjConv)
        {
          #pragma unroll
          for (int ocb = 0; ocb < OCB; ++ocb)
          {
            spatRowSelf[ocb] = (t == 0) ? spatIn[ocb].template select<BOW * BC, 1>(0).read()
                                        : spatIn[ocb].template select<BOW * BC, 1>(BOW * BC).read();
          }
        }
        barrier(); // all threads have read the spatial blocks, which the row-split exchange overwrites

        #pragma unroll
        for (int e = 0; e < expdConvOCB / 2; ++e)
        {
          const int eocb = t * (expdConvOCB / 2) + e;
          expdHalf[e] = pwConvBlock(spatIn, eocb, this->expdConv);
        }
      }

      // Row-split exchange: each thread writes row (1 - t) of its 4 expansion blocks (1 KB) to tile SLM
      simd<ActT, BOW * BC> expdRow[expdConvOCB];
      #pragma unroll
      for (int e = 0; e < expdConvOCB / 2; ++e)
      {
        simd<ActT, BOW * BC> sendRow = (t == 0) ? expdHalf[e].template select<BOW * BC, 1>(BOW * BC).read()
                                                : expdHalf[e].template select<BOW * BC, 1>(0).read();
        slmStore(tileOffset + (t * (expdConvOCB / 2) + e) * rowBytes, sendRow);
      }
      barrier();

      #pragma unroll
      for (int e = 0; e < expdConvOCB / 2; ++e)
      {
        simd<ActT, BOW * BC> ownRow = (t == 0) ? expdHalf[e].template select<BOW * BC, 1>(0).read()
                                               : expdHalf[e].template select<BOW * BC, 1>(BOW * BC).read();
        simd<ActT, BOW * BC> peerRow =
          slmLoad<ActT, rowBytes>(tileOffset + ((1 - t) * (expdConvOCB / 2) + e) * rowBytes);
        expdRow[e]                   = (t == 0) ? ownRow  : peerRow;
        expdRow[e + expdConvOCB / 2] = (t == 0) ? peerRow : ownRow;
      }

      if constexpr (hasProjConv)
      {
        simd<ActT, BOW * BC> projRow[OCB];
        #pragma unroll
        for (int ocb = 0; ocb < OCB; ++ocb)
        {
          projRow[ocb] = pwConvBlock<expdConvOCB, true, 1>(expdRow, ocb, this->projConv,
                                                           &spatRowSelf[ocb], this->projConvResScale);
          dst.template storeBlock2D<1, BOW>(ocb * BC, oh + t, ow, projRow[ocb]);
        }
        if constexpr (hasFeConv)
          storeFeConv<OCB, 1>(projRow, oh + t, ow);
      }
      else
        storeFeConv<expdConvOCB, 1>(expdRow, oh + t, ow);
    }
  #endif

    // Computes a tile (TOCB > 1): thread t computes block t of the spatial convolution and of the
    // projection, the expansion blocks [t * expdConvOCB / TOCB, (t + 1) * expdConvOCB / TOCB) and 1/TOCB of
    // the feature head. A phase reads its input blocks from SLM and synchronizes before overwriting them.
    oidn_inline void computeTile(const WorkGroupItem<3>& it) const
    {
      slm_init<groupSLMBytes>();
      const int t    = it.getLocalID<0>();
      const int oh   = it.getGlobalID<1>() * BOH;
      const int ow   = it.getGlobalID<2>() * BOW;
      const int tile = it.getLocalID<1>() * it.getLocalSize<2>() + it.getLocalID<2>(); // in the work-group
      const uint32_t tileOffset = tile * tileSLMBytes;

      ActBlock spatConvOut;
      {
        AccumRows accumRows[1] = {};
        InRows inRows;
        accumulate(accumRows, inRows, t * BC, oh, ow);
        const simd<float, BC> scaleVec = spatConv.scale.loadBlock<BC>(t * BC);
        const simd<float, BC> biasVec  = spatConv.bias.loadBlock<BC>(t * BC);
        spatConvOut = quantizeBlock(accumRows[0], scaleVec, biasVec);
      }
      if constexpr (!hasExpdConv)
        dst.template storeBlock2D<BOH, BOW>(t * BC, oh, ow, spatConvOut);
      slmStore(tileOffset + t * blockBytes, spatConvOut);
      barrier();

      if constexpr (hasExpdConv)
      {
        {
          ActBlock spatConvIn[OCB];
          #pragma unroll
          for (int ocb = 0; ocb < OCB; ++ocb)
            spatConvIn[ocb] = slmLoad<ActT, blockBytes>(tileOffset + ocb * blockBytes);
          barrier(); // all threads have read the spatial blocks, which the expansion overwrites

          #pragma unroll
          for (int e = 0; e < expdConvOCB / TOCB; ++e)
          {
            const int eocb = t * (expdConvOCB / TOCB) + e;
            slmStore(tileOffset + eocb * blockBytes, pwConvBlock(spatConvIn, eocb, this->expdConv));
          }
        }
        barrier();

        if constexpr (hasProjConv)
        {
          ActBlock projConvOut;
          {
            ActBlock expdConvIn[expdConvOCB];
            #pragma unroll
            for (int eocb = 0; eocb < expdConvOCB; ++eocb)
              expdConvIn[eocb] = slmLoad<ActT, blockBytes>(tileOffset + eocb * blockBytes);
            if constexpr (hasFeConv)
              barrier(); // all threads have read the expansion, which the projection overwrites
            projConvOut = pwConvBlock<expdConvOCB, true>(expdConvIn, t, this->projConv,
                                                         &spatConvOut, this->projConvResScale);
          }
          if constexpr (pool)
            storePooled(projConvOut, t * BC, oh, ow);
          else
            dst.template storeBlock2D<BOH, BOW>(t * BC, oh, ow, projConvOut);

          if constexpr (hasFeConv)
          {
            slmStore(tileOffset + t * blockBytes, projConvOut);
            barrier();
            storeTileFeConv<OCB>(t, tileOffset, oh, ow);
          }
        }
        else
          storeTileFeConv<expdConvOCB>(t, tileOffset, oh, ow);
      }
      else
        storeTileFeConv<OCB>(t, tileOffset, oh, ow);
    }

    oidn_inline void operator ()(const WorkGroupItem<3>& it) const SYCL_ESIMD_FUNCTION
    {
      if constexpr (TOCB > 1)
      {
      #if defined(OIDN_ARCH_XEHPG)
        if constexpr (TOCB == 2 && upAdd)
          computeTile2Dec(it);
        else
      #endif
          computeTile(it);
        return;
      }

      // A work-item computes the output channel block of its local ID, or all of them with pointwise
      // convolutions
      const int oc0 = (hasFeConv || hasExpdConv) ? 0 : it.getLocalID<0>() * BC;
      const int oh  = it.getGlobalID<1>() * BOH;
      const int ow  = it.getGlobalID<2>() * BOW;

      ActBlock spatConvOut[OCB];
      if constexpr (upAddRows)
      {
        // The input rows of each input channel block are computed once for all output blocks
        AccumRows accumRows[OCB] = {};
        for (int c = 0; c < src.C; c += BC)
        {
          UpAddRows inRows;
          computeUpAddRows(inRows, c, oh, ow);
          accumulateUpAdd(accumRows, inRows, c, std::make_integer_sequence<int, OCB>());
        }
        quantizeBlocks(spatConvOut, accumRows, std::make_integer_sequence<int, OCB>());
      }
      else
      {
      #if defined(OIDN_ARCH_XEHPG)
        // Compute pairs of output channel blocks per pass over src for encoder blocks, cutting src loads
        if constexpr (BOH == 2 && !hasFeConv && OCB >= 2)
        {
          #pragma unroll
          for (int ocb = 0; ocb + 1 < OCB; ocb += 2)
          {
            const int oc = oc0 + ocb * BC;
            AccumRows accumRows[2] = {};
            InRows inRows;
            accumulate(accumRows, inRows, oc, oh, ow);

            #pragma unroll
            for (int b = 0; b < 2; ++b)
            {
              const simd<float, BC> scaleVec = spatConv.scale.loadBlock<BC>(oc + b * BC);
              const simd<float, BC> biasVec  = spatConv.bias.loadBlock<BC>(oc + b * BC);
              spatConvOut[ocb + b] = quantizeBlock(accumRows[b], scaleVec, biasVec);
              if constexpr (!hasExpdConv)
                dst.template storeBlock2D<BOH, BOW>(oc + b * BC, oh, ow, spatConvOut[ocb + b]);
            }
          }
          if constexpr (OCB % 2 != 0)
          {
            constexpr int ocb = OCB - 1;
            const int oc = oc0 + ocb * BC;
            AccumRows accumRows[1] = {};
            InRows inRows;
            accumulate(accumRows, inRows, oc, oh, ow);

            const simd<float, BC> scaleVec = spatConv.scale.loadBlock<BC>(oc);
            const simd<float, BC> biasVec  = spatConv.bias.loadBlock<BC>(oc);
            spatConvOut[ocb] = quantizeBlock(accumRows[0], scaleVec, biasVec);
            if constexpr (!hasExpdConv)
              dst.template storeBlock2D<BOH, BOW>(oc, oh, ow, spatConvOut[ocb]);
          }
        }
        else
      #endif
        {
          #pragma unroll
          for (int ocb = 0; ocb < OCB; ++ocb)
          {
            const int oc = oc0 + ocb * BC;
            AccumRows accumRows[1] = {};
            InRows inRows;
            accumulate(accumRows, inRows, oc, oh, ow);

            const simd<float, BC> scaleVec = spatConv.scale.loadBlock<BC>(oc);
            const simd<float, BC> biasVec  = spatConv.bias.loadBlock<BC>(oc);
            spatConvOut[ocb] = quantizeBlock(accumRows[0], scaleVec, biasVec);
            if constexpr (!hasExpdConv)
              dst.template storeBlock2D<BOH, BOW>(oc, oh, ow, spatConvOut[ocb]);
          }
        }
      }

      if constexpr (hasExpdConv)
      {
        ActBlock expdConvOut[expdConvOCB];
        #pragma unroll
        for (int eocb = 0; eocb < expdConvOCB; ++eocb)
          expdConvOut[eocb] = pwConvBlock(spatConvOut, eocb, this->expdConv);

        if constexpr (hasProjConv)
        {
          // The output of the block, pooled with pool
          ActBlock projConvOut[OCB];
          #pragma unroll
          for (int ocb = 0; ocb < OCB; ++ocb)
          {
            projConvOut[ocb] = pwConvBlock<expdConvOCB, true>(expdConvOut, ocb, this->projConv,
                                                              &spatConvOut[ocb], this->projConvResScale);
            if constexpr (pool)
              storePooled(projConvOut[ocb], ocb * BC, oh, ow);
            else
              dst.template storeBlock2D<BOH, BOW>(ocb * BC, oh, ow, projConvOut[ocb]);
          }
          if constexpr (hasFeConv)
            storeFeConv(projConvOut, oh, ow);
        }
        else
          storeFeConv(expdConvOut, oh, ow);
      }
      else if constexpr (hasFeConv)
        storeFeConv(spatConvOut, oh, ow);
    }

    // Returns the global size for the padded output channels and the size of the source: a work-item
    // computes OC output channels of a block of pixels, or with TOCB > 1 one channel block of its tile
    static WorkDim<3> getGlobalSize(int paddedOC, int H, int W)
    {
      return {paddedOC / OC * TOCB, ceil_div(H, BOH), ceil_div(W, BOW)};
    }

    // Returns the work-group size for the global size (see getGlobalSize), which it may round up
    static WorkDim<3> getGroupSize(WorkDim<3>& globalSize)
    {
      WorkDim<3> groupSize = {globalSize[0], 1, 1};

    #if defined(OIDN_ARCH_XEHPG)
      // DPAS with EU fusion needs an even number of threads per group: round up one of the spatial
      // dimensions, which the kernel bounds-checks
      if (globalSize[0] % 2 != 0 && globalSize[1] % 2 != 0 && globalSize[2] % 2 != 0)
      {
        globalSize[2]++;
        groupSize[2]++;
      }
    #endif

      for (; ;)
      {
        bool updated = false;

        // Try to grow one of the spatial dimensions (1 or 2), the smaller first
        int dim = (groupSize[1] * BOH < groupSize[2] * BOW) ? 1 : 2;
        for (int i = 0; i < 2 && !updated; ++i, dim = 3-dim)
        {
          const int maxDiv = maxGroupSize / (groupSize[0] * groupSize[3-dim]);
          for (int div = groupSize[dim] + 1; div <= maxDiv && !updated; ++div)
          {
            if (globalSize[dim] % div == 0
              #if defined(OIDN_ARCH_XEHPG)
                && (groupSize[0] * groupSize[3-dim] * div) % 2 == 0 // even number of threads
              #endif
               )
            {
              groupSize[dim] = div;
              updated = true;
            }
          }
        }

        if (!updated)
          break;
      }

      return groupSize;
    }
  };

  // Block op of a kernel
  template<typename EngineT, typename Kernel>
  class SYCLConvBlock : public ConvBlock
  {
    using Traits = typename Kernel::Traits;

  public:
    SYCLConvBlock(EngineT* engine, const ConvBlockDesc& desc)
      : ConvBlock(desc),
        engine(engine)
    {
      if (hasUpSrc() != Kernel::hasUpSrc || hasExpdConv() != Kernel::hasExpdConv ||
          hasProjConv() != Kernel::hasProjConv || hasFeConv() != Kernel::hasFeConv)
        throw std::invalid_argument("the convolution block does not match the kernel");

      checkSrcDesc(spatConvDesc.srcDesc);
      if constexpr (Kernel::hasUpSrc)
        checkSrcDesc(upSrcDesc);

      checkConvDesc(spatConvDesc, "spat_conv");
      if (spatConvDesc.weightDesc.getH() != Kernel::KH || spatConvDesc.weightDesc.getW() != Kernel::KW)
        throw std::invalid_argument("unsupported spat_conv kernel size");

      // With pointwise convolutions, the kernel computes all output channel blocks
      if constexpr (Kernel::hasExpdConv || Kernel::hasFeConv)
      {
        if (spatConvDesc.weightDesc.getPaddedO() != Kernel::OC)
          throw std::invalid_argument("unsupported spat_conv output channel count");
      }

      // The pointwise convolutions have their weights in the layout and data type of the spatial one
      if constexpr (Kernel::hasExpdConv)
      {
        checkConvDesc(expdConvDesc, "expd_conv");
        if (expdConvDesc.weightDesc.getPaddedO() != Kernel::expdConvOC)
          throw std::invalid_argument("unsupported expd_conv output channel count");
      }
      if constexpr (Kernel::hasProjConv)
        checkConvDesc(projConvDesc, "proj_conv");
      if constexpr (Kernel::hasFeConv)
      {
        checkConvDesc(feConvDesc, "fe_conv");

        // Pad the HWC destinations to the rows and the pixel channel strides of the kernel
        if constexpr (Kernel::hasFeConvSplit)
        {
          feConvDstDesc  = padFeConvDstDesc(feConvDstDesc,  Kernel::feConvSplitAPaddedC);
          feConvDstBDesc = padFeConvDstDesc(feConvDstBDesc, Kernel::feConvSplitBPaddedC);
        }
        else
          feConvDstDesc = padFeConvDstDesc(feConvDstDesc, Kernel::featPaddedC);
      }
    }

    Engine* getEngine() const override { return engine; }

    void submitKernels(const Ref<CancellationToken>& ct) override
    {
      Kernel kernel;
      if (!src || !spatConv.weight || (Kernel::hasDst && !dst))
        throw std::logic_error("convolution block argument not set");
      kernel.src      = *src;
      kernel.spatConv = getKernelConv(spatConv);
      if constexpr (Kernel::hasDst)
        kernel.dst    = *dst;

      if constexpr (Kernel::hasUpSrc)
      {
        if (!upSrc)
          throw std::logic_error("convolution block argument not set");
        kernel.upSrc = *upSrc;
      }

      if constexpr (Kernel::hasFeConv)
      {
        if (!feConv.weight || !feConvDst || (Kernel::hasFeConvSplit && !feConvDstB))
          throw std::logic_error("fe_conv argument not set");
        kernel.feConv       = getKernelConv(feConv);
        kernel.feConvDst    = *feConvDst;
        if constexpr (Kernel::hasFeConvSplit)
          kernel.feConvDstB = *feConvDstB;
      }

      if constexpr (Kernel::hasExpdConv)
      {
        if (!expdConv.weight)
          throw std::logic_error("expd_conv argument not set");
        kernel.expdConv = getKernelConv(expdConv);
      }

      if constexpr (Kernel::hasProjConv)
      {
        if (!projConv.weight)
          throw std::logic_error("proj_conv argument not set");
        kernel.projConv         = getKernelConv(projConv);
        kernel.projConvResScale = projConvResScale;
      }

      WorkDim<3> globalSize = Kernel::getGlobalSize(spatConvDesc.weightDesc.getPaddedO(),
                                                    spatConvDesc.srcDesc.getH(), spatConvDesc.srcDesc.getW());
      WorkDim<3> groupSize = Kernel::getGroupSize(globalSize);

    #if defined(OIDN_ARCH_XEHPG)
      // An Xe-HPG GRF is half as large, so the normal GRF cannot hold the accumulators, the input rows
      // and the weights without heavy spills: large GRF is a large net win despite the lower occupancy.
      // On Xe2 and Xe-HPC, it would only cut the occupancy.
      engine->submitESIMDKernelWithLargeGRF(globalSize / groupSize, groupSize, kernel);
    #else
      if constexpr (Kernel::largeGRF)
        engine->submitESIMDKernelWithLargeGRF(globalSize / groupSize, groupSize, kernel);
      else
        engine->submitESIMDKernel(globalSize / groupSize, groupSize, kernel);
    #endif
    }

  private:
    // Returns the parameters of a convolution of the block for the kernel
    static SYCLConvParams getKernelConv(const ConvParams& conv)
    {
      SYCLConvParams kernelConv;
      kernelConv.weight = *conv.weight;
      kernelConv.scale  = *conv.scale;
      kernelConv.bias   = *conv.bias;
      return kernelConv;
    }

    static void checkSrcDesc(const TensorDesc& desc)
    {
      if (desc.layout != Traits::actLayout || desc.dataType != Kernel::actType)
        throw std::invalid_argument("unsupported convolution block source layout/data type");
    }

    // Checks the layouts and data types of the weights, scale and bias of a convolution of the kernel
    static void checkConvDesc(const ConvDesc& desc, const std::string& name)
    {
      if (desc.weightDesc.layout != Traits::weightLayout ||
          desc.weightDesc.dataType != Traits::weightDataType)
        throw std::invalid_argument("unsupported " + name + " weight layout/data type");
      if (desc.scaleDesc.layout != TensorLayout::x || desc.scaleDesc.dataType != DataType::Float32)
        throw std::invalid_argument("unsupported " + name + " scale layout/data type");
      if (desc.biasDesc.layout != TensorLayout::x || desc.biasDesc.dataType != DataType::Float32)
        throw std::invalid_argument("unsupported " + name + " bias layout/data type");
    }

    // Returns an HWC destination of the feature convolution padded to the paddedC channels of its pixels
    // and to whole shuffled rows
    static TensorDesc padFeConvDstDesc(const TensorDesc& desc, int paddedC)
    {
      assert(paddedC >= desc.getC()); // the dispatcher selects the kernel for the channels
      const TensorDims paddedDims{paddedC, desc.getH(), round_up(desc.getW(), 2 * Kernel::BOW)};
      return TensorDesc(desc.dims, paddedDims, desc.layout, desc.dataType);
    }

    EngineT* engine;
  };

  // Returns the op of the kernel of the given parameters, which the block must have
  template<typename EngineT, int OCB = 1, int expdConvOCB = 0, bool projConv = false, int feConvOC = 0,
           int feConvSplitA = 0, int feConvSplitB = 0, bool pool = false, bool upAdd = false, int TOCB = 1>
  Ref<ConvBlock> makeSYCLConvBlock(EngineT* engine, const ConvBlockDesc& desc)
  {
    using Kernel = SYCLConvBlockKernel<OCB, expdConvOCB, projConv, feConvOC, feConvSplitA, feConvSplitB,
                                       pool, upAdd, TOCB>;
    if (desc.feConvSplitA != feConvSplitA || desc.feConvSplitB != feConvSplitB || desc.pool != pool)
      throw std::invalid_argument("the convolution block does not match the kernel");
    return makeRef<SYCLConvBlock<EngineT, Kernel>>(engine, desc);
  }

  // Returns the op of the kernel with a feature head of feConvOC raw channels, which the models have in
  // two sizes
  template<typename EngineT, int OCB, int expdConvOCB, bool projConv, bool upAdd,
           int feConvOCNarrow, int feConvOCWide, int TOCB = 1>
  Ref<ConvBlock> makeSYCLConvBlock(EngineT* engine, const ConvBlockDesc& desc, int feConvOC)
  {
    if (feConvOC == feConvOCNarrow)
      return makeSYCLConvBlock<EngineT, OCB, expdConvOCB, projConv, feConvOCNarrow,
                               0, 0, false, upAdd, TOCB>(engine, desc);
    if constexpr (feConvOCWide != feConvOCNarrow)
    {
      if (feConvOC == feConvOCWide)
        return makeSYCLConvBlock<EngineT, OCB, expdConvOCB, projConv, feConvOCWide,
                                 0, 0, false, upAdd, TOCB>(engine, desc);
    }
    throw std::invalid_argument("unsupported fe_conv output channel count");
  }

  // Returns the op of the kernel of the shape of the block. Only the shapes of the blocks of the models
  // are compiled: every other one would cost device kernels, so it throws instead. This is what the
  // build instantiates, not a correctness limit, and only this dispatcher may consult the model
  // (core/kpunet_model.h) to decide it: the kernel itself stays model-agnostic.
  template<typename EngineT>
  Ref<ConvBlock> newSYCLConvBlock(EngineT* engine, const ConvBlockDesc& desc)
  {
    using Kernel = SYCLConvBlockKernel<>;
    constexpr int BC  = Kernel::BC;
    constexpr int BOC = Kernel::BOC;

    // The widths of the blocks of the models, whose expansions double them
    constexpr int ocb96  = 96 / BC;
    constexpr int ocb128 = 128 / BC;

    // The coarse 128-channel encoder and bottleneck blocks split their channel blocks across 4 threads
    // per tile on Xe2/Xe3 (fits normal GRF at full occupancy) and Xe-HPG. On Xe-HPG, the 96-channel
    // decoder blocks split across 3 threads per tile, and the 128-channel decoder blocks use 2 threads
    // per tile (row-split projection and feature head) to fit the 256-GRF budget at BOH = 2 without
    // spilling.
  #if defined(OIDN_ARCH_XEHPG)
    constexpr int coarseTOCB = ocb128;
    constexpr int dec96TOCB  = ocb96;
    constexpr int dec128TOCB = 2;
  #elif defined(OIDN_ARCH_XE2)
    constexpr int coarseTOCB = ocb128;
    constexpr int dec96TOCB  = 1;
    constexpr int dec128TOCB = 1;
  #else
    constexpr int coarseTOCB = 1;
    constexpr int dec96TOCB  = 1;
    constexpr int dec128TOCB = 1;
  #endif

    const int paddedOC = desc.spatConvDesc.weightDesc.getPaddedO();
    if (paddedOC <= 0 || paddedOC % BC != 0)
      throw std::invalid_argument("the output channels of spat_conv must be a positive multiple of the "
                                  "channel block");
    const int  OCB         = paddedOC / BC;
    const bool hasExpdConv = bool(desc.expdConvDesc);
    const bool hasProjConv = bool(desc.projConvDesc);
    const bool hasFeConv   = bool(desc.feConvDesc);
    const bool hasUpSrc    = (desc.upSrcDesc.dataType != DataType::Undefined);
    if (hasExpdConv && desc.expdConvDesc.weightDesc.getPaddedO() != 2 * paddedOC)
      throw std::invalid_argument("unsupported expansion of expd_conv");

    if (hasFeConv)
    {
      // The raw output channels of a feature head are feConvShuffleC per feature: K=3 and K=5 models
      // each have one coarsest size (K*K taps), one middle size (K*K + upsample + blend), and one
      // finest size (maxKPUNetFeatureC).
      using NarrowFeat = KPUNetFeatures<false, 3>;
      using WideFeat   = KPUNetFeatures<false, 5>;
      constexpr int feConvOCCoarsestNarrow = round_up(feConvShuffleC * NarrowFeat::coarsestC, BOC);
      constexpr int feConvOCCoarsestWide   = round_up(feConvShuffleC * WideFeat::coarsestC,   BOC);
      constexpr int feConvOCMiddleNarrow   = round_up(feConvShuffleC * NarrowFeat::middleC,   BOC);
      constexpr int feConvOCMiddleWide     = round_up(feConvShuffleC * WideFeat::middleC,     BOC);
      constexpr int feConvOCFinest         = round_up(feConvShuffleC * maxKPUNetFeatureC,     BOC);
      const int feConvOC = round_up(desc.feConvDesc.weightDesc.getO(), BOC);

      // The second block of the bottleneck: only the spatial convolution before the feature head
      if (!hasExpdConv && !hasUpSrc)
      {
        if (OCB == ocb128)
          return makeSYCLConvBlock<EngineT, ocb128, 0, false, false,
                                   feConvOCCoarsestNarrow, feConvOCCoarsestWide, coarseTOCB>(engine, desc, feConvOC);
        throw std::invalid_argument("unsupported width of a block with only fe_conv");
      }

      // The decoder levels
      if (!hasExpdConv || !hasUpSrc)
        throw std::invalid_argument("expd_conv and an added upsampled source are only supported together "
                                    "in a block with fe_conv");
      if (hasProjConv)
      {
        if (OCB == ocb96)
          return makeSYCLConvBlock<EngineT, ocb96, 2 * ocb96, true, true, feConvOCMiddleNarrow,
                                   feConvOCMiddleWide, dec96TOCB>(engine, desc, feConvOC);
        if (OCB == ocb128)
          return makeSYCLConvBlock<EngineT, ocb128, 2 * ocb128, true, true, feConvOCMiddleNarrow,
                                   feConvOCMiddleWide, dec128TOCB>(engine, desc, feConvOC);
      }
      else if (OCB == ocb128 && feConvOC == feConvOCFinest)
      {
        // The finest level, whose features only the temporal model splits, into group A of the
        // OutputFilter and group B of the InputPyramid: the group sizes are compile-time (channel run
        // widths and a base offset in the store)
        using TemporalFeat = KPUNetFeatures<true, 3>;
        if (desc.feConvSplitA == TemporalFeat::A && desc.feConvSplitB == TemporalFeat::B)
          return makeSYCLConvBlock<EngineT, ocb128, 2 * ocb128, false, feConvOCFinest,
                                   TemporalFeat::A, TemporalFeat::B, false, true, dec128TOCB>(engine, desc);
        if (desc.feConvSplitA == 0)
          return makeSYCLConvBlock<EngineT, ocb128, 2 * ocb128, false, feConvOCFinest,
                                   0, 0, false, true, dec128TOCB>(engine, desc);
      }
      throw std::invalid_argument("unsupported shape of a block with fe_conv");
    }

    // The encoder levels
    if (desc.pool)
    {
      if (!hasProjConv)
        throw std::invalid_argument("a pooled block needs expd_conv and proj_conv");
      if (OCB == ocb96)
        return makeSYCLConvBlock<EngineT, ocb96, 2 * ocb96, true, 0, 0, 0, true>(engine, desc);
      if (OCB == ocb128)
        return makeSYCLConvBlock<EngineT, ocb128, 2 * ocb128, true, 0, 0, 0, true, false,
                                 coarseTOCB>(engine, desc);
      throw std::invalid_argument("unsupported width of a pooled block");
    }

    // The first block of the bottleneck: only the spatial convolution
    if (hasExpdConv)
      throw std::invalid_argument("expd_conv needs the block to be pooled or to have fe_conv");
    return makeSYCLConvBlock<EngineT>(engine, desc);
  }

OIDN_ARCH_XE_NAMESPACE_END
OIDN_NAMESPACE_END
