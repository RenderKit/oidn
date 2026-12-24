// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "tensor_layout.h"
#include "vec.h"

// ISPC forward declarations
namespace ispc
{
  struct TensorAccessor1D;
  struct TensorAccessor3D_chw;
  struct TensorAccessor3D_ChwBc;
  struct TensorAccessor4D_IOhwBiBo;
  struct TensorAccessor4D_OIhwPoQiRoSi;
};

OIDN_NAMESPACE_BEGIN

#if defined(OIDN_COMPILE_SYCL)
  // Block messages carry 1, 2, 3, 4, 8, 16, 32 or 64 dwords, and on Xe2 and Xe-HPC also 64 qwords
  // from an 8-byte aligned address, so larger blocks are split into several messages
  constexpr int getBlockDwords(int n)
  {
  #if defined(OIDN_ARCH_XE2) || defined(OIDN_ARCH_XEHPC)
    if (n >= 128)
      return 128;
  #endif
    return (n >= 64) ? 64 : (n >= 32) ? 32 : (n >= 16) ? 16 : (n >= 8) ? 8 : (n >= 4) ? 4 : n;
  }

  template<int N>
  oidn_inline simd<uint32_t, N> loadDwords(const uint32_t* ptr)
  {
    constexpr int n = getBlockDwords(N);
    if constexpr (n < N)
    {
      simd<uint32_t, N> dwords;
      dwords.template select<n, 1>(0) = loadDwords<n>(ptr);
      dwords.template select<N - n, 1>(n) = loadDwords<N - n>(ptr + n);
      return dwords;
    }
    else if constexpr (N == 128)
    {
      simd<uint64_t, 64> qwords = lsc_block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(ptr));
      return qwords.template bit_cast_view<uint32_t>();
    }
    else
      return lsc_block_load<uint32_t, N>(ptr);
  }

  template<int N>
  oidn_inline void storeDwords(uint32_t* ptr, simd<uint32_t, N> dwords)
  {
    constexpr int n = getBlockDwords(N);
    if constexpr (n < N)
    {
      storeDwords<n>(ptr, dwords.template select<n, 1>(0));
      storeDwords<N - n>(ptr + n, dwords.template select<N - n, 1>(n));
    }
    else if constexpr (N == 128)
    {
      simd<uint64_t, 64> qwords = dwords.template bit_cast_view<uint64_t>();
      lsc_block_store<uint64_t, 64>(reinterpret_cast<uint64_t*>(ptr), qwords);
    }
    else
      lsc_block_store<uint32_t, N>(ptr, dwords);
  }

  // Loads the N elements from ptr with block loads. The address must be 4-byte aligned, or 8-byte
  // aligned if they are more than 256 bytes (see getBlockDwords).
  template<typename T, int N>
  oidn_inline simd<T, N> loadBlock(const T* ptr)
  {
    static_assert(N * sizeof(T) % 4 == 0, "the block must be whole dwords");
    simd<uint32_t, N * sizeof(T) / 4> dwords =
      loadDwords<N * sizeof(T) / 4>(reinterpret_cast<const uint32_t*>(ptr));
    return dwords.template bit_cast_view<T>();
  }

  // Stores the N elements to ptr with block stores, with the alignment of loadBlock
  template<typename T, int N>
  oidn_inline void storeBlock(T* ptr, simd<T, N> block)
  {
    static_assert(N * sizeof(T) % 4 == 0, "the block must be whole dwords");
    storeDwords<N * sizeof(T) / 4>(reinterpret_cast<uint32_t*>(ptr), block.template bit_cast_view<uint32_t>());
  }
#endif

  // An accessor is its layout's indexer plus the data pointer and the padded dimensions, so the
  // strides and BC are reached directly on it (acc.hByteStride)
  template<DataType dataType>
  struct TensorAccessor1D : TensorIndexer<dataType, TensorLayout::x>
  {
    using T = typename StorageTypeOf<dataType>::Type; // element the accessor yields

    oidn_global char* ptr;
    int X; // padded dimensions

    TensorAccessor1D() = default;

    oidn_host_device_inline TensorAccessor1D(oidn_global void* data, int X)
      : ptr(static_cast<oidn_global char*>(data)),
        X(X) {}

    oidn_host_device_inline oidn_global T& operator ()(int x) const
    {
      return *reinterpret_cast<oidn_global T*>(ptr + this->getByteOffset(x));
    }

  #if defined(OIDN_COMPILE_SYCL)
    // Loads the N elements from x with block loads. They must be inside the tensor, and their address
    // 4-byte aligned, or 8-byte aligned if they are more than 256 bytes (see getBlockDwords).
    template<int N>
    oidn_inline simd<T, N> loadBlock(int x) const
    {
      static_assert(N * sizeof(T) % 4 == 0, "the block must be whole dwords");
      const uint32_t* blockPtr = reinterpret_cast<const uint32_t*>(&(*this)(x));
      simd<uint32_t, N * sizeof(T) / 4> dwords = loadDwords<N * sizeof(T) / 4>(blockPtr);
      return dwords.template bit_cast_view<T>();
    }
  #endif
  };

  template<DataType dataType, TensorLayout layout>
  struct TensorAccessor3D : TensorIndexer<dataType, layout>
  {
    using T = typename StorageTypeOf<dataType>::Type; // element the accessor yields

    oidn_global char* ptr;
    int C, H, W; // padded dimensions

    TensorAccessor3D() = default;

    oidn_host_device_inline TensorAccessor3D(oidn_global void* data, int C, int H, int W)
      : TensorIndexer<dataType, layout>(C, H, W),
        ptr(static_cast<oidn_global char*>(data)), C(C), H(H), W(W) {}

    oidn_host_device_inline oidn_global T& operator ()(int c, int h, int w) const
    {
      return *reinterpret_cast<oidn_global T*>(ptr + this->getByteOffset(c, h, w));
    }

    oidn_host_device_inline vec3<T> get3(int c, int h, int w) const
    {
      return vec3<T>((*this)(c,   h, w),
                     (*this)(c+1, h, w),
                     (*this)(c+2, h, w));
    }

    oidn_host_device_inline void set3(int c, int h, int w, vec3<T> value) const
    {
      (*this)(c,   h, w) = value.x;
      (*this)(c+1, h, w) = value.y;
      (*this)(c+2, h, w) = value.z;
    }

  #if defined(OIDN_COMPILE_SYCL)
    // Gathers the elements of channel c at the per-lane coordinates (h, w)
    template<int BW>
    oidn_inline simd<T, BW> gather(int c, simd<int, BW> h, simd<int, BW> w, simd_mask<BW> mask) const
    {
      return lsc_gather<T>(reinterpret_cast<const T*>(ptr), this->getByteOffset(c, h, w), mask);
    }

    // Gathers the first C channels of the pixels at the per-lane columns w of row h, as dwords (hwc
    // only). A gather returns the dwords of the pixels plane by plane (dword i of every pixel, then
    // dword i + 1), so each channel is extracted with one strided move.
    template<int C, int BW>
    oidn_inline std::array<simd<T, BW>, C> gather(int h, simd<int, BW> w, simd_mask<BW> mask) const
    {
      static_assert(layout == TensorLayout::hwc, "the channels of a pixel must be contiguous");
      constexpr int dwordC = 4 / int(sizeof(T)); // channels per dword
      static_assert(C % dwordC == 0, "the channels must be gathered as whole dwords");
      constexpr int dwordN = C / dwordC;         // dwords per pixel

      const uint32_t* base = reinterpret_cast<const uint32_t*>(ptr);
      const simd<uint32_t, BW> offset = this->getByteOffset(0, h, w);
      simd<uint32_t, BW * dwordN> planes = lsc_gather<uint32_t, dwordN>(base, offset, mask);
      auto elems = planes.template bit_cast_view<T>();
      std::array<simd<T, BW>, C> value;
      #pragma unroll
      for (int c = 0; c < C; ++c)
        value[c] = elems.template select<BW, dwordC>((c / dwordC) * BW * dwordC + c % dwordC);
      return value;
    }

    // Loads the N elements that are contiguous from (c, h, w) with block loads. They must be inside
    // the tensor, and their address 4-byte aligned, or 8-byte aligned if they are more than 256 bytes
    // (see getBlockDwords).
    template<int N>
    oidn_inline simd<T, N> loadBlock(int c, int h, int w) const
    {
      static_assert(N * sizeof(T) % 4 == 0, "the block must be whole dwords");
      const uint32_t* blockPtr = reinterpret_cast<const uint32_t*>(&(*this)(c, h, w));
      simd<uint32_t, N * sizeof(T) / 4> dwords = loadDwords<N * sizeof(T) / 4>(blockPtr);
      return dwords.template bit_cast_view<T>();
    }

    // Stores the N elements that are contiguous from (c, h, w) with block stores. They must be inside
    // the tensor, and their address 4-byte aligned, or 8-byte aligned if they are more than 256 bytes
    // (see getBlockDwords).
    template<int N>
    oidn_inline void storeBlock(int c, int h, int w, simd<T, N> block) const
    {
      static_assert(N * sizeof(T) % 4 == 0, "the block must be whole dwords");
      uint32_t* blockPtr = reinterpret_cast<uint32_t*>(&(*this)(c, h, w));
      storeDwords<N * sizeof(T) / 4>(blockPtr, block.template bit_cast_view<uint32_t>());
    }

    // Loads a BH x BW block of pixels of channel c from (h, w), which is zero outside the padded
    // tensor. In a blocked layout, the pixels are the channel block from c. In chw, alignW is w modulo
    // the elements of a dword: the loaded columns are widened to whole dwords, from which the block is
    // extracted. On Xe2 and Xe-HPC, the whole padded plane of the channel (block) is the surface of 2D
    // block loads (see storeBlock2D); otherwise the rows are block loads, and at the edges of the plane
    // gathers (chw) or predicated block loads of the pixels (blocked).
    template<int BH, int BW, int alignW = 0>
    oidn_inline auto loadBlock2D(int c, int h, int w) const
    {
      static_assert(layout != TensorLayout::hwc, "the pixels of a channel must be contiguous");
      if constexpr (layout == TensorLayout::chw)
      {
        constexpr int dwordN = 4 / int(sizeof(T)); // elements per dword
        static_assert(alignW >= 0 && alignW < dwordN, "invalid alignment");
        constexpr int loadW = round_up(alignW + BW, dwordN); // loaded columns, from w - alignW

      #if defined(OIDN_ARCH_XE2) || defined(OIDN_ARCH_XEHPC)
        const uint32_t surfWidth  = this->hByteStride - 1; // bytes - 1
        const uint32_t surfHeight = uint32_t(H) - 1;       // rows - 1
        simd<T, BH * loadW> rows =
          load_2d<T, loadW, BH>(&(*this)(c, 0, 0), surfWidth, surfHeight, surfWidth, w - alignW, h);
        if constexpr (loadW == BW)
          return rows;
        else
        {
          simd<T, BH * BW> block;
          #pragma unroll
          for (int bh = 0; bh < BH; ++bh)
            block.template select<BW, 1>(bh * BW) = rows.template select<BW, 1>(bh * loadW + alignW);
          return block;
        }
      #else
        const bool inside = (w - alignW >= 0) && (w - alignW + loadW <= W);
        const simd<int, BW> cols(w, 1);
        const simd_mask<BW> colMask = (cols >= 0) & (cols < W);
        const simd<uint32_t, BW> colOffsets = simd<uint32_t, BW>(cols) * this->wByteStride;

        simd<T, BH * BW> block;
        #pragma unroll
        for (int bh = 0; bh < BH; ++bh)
        {
          const int row = h + bh;
          if (row < 0 || row >= H)
            block.template select<BW, 1>(bh * BW) = simd<T, BW>(0);
          else if (inside)
          {
            const uint32_t* rowPtr = reinterpret_cast<const uint32_t*>(&(*this)(c, row, w - alignW));
            simd<uint32_t, loadW / dwordN> dwords = loadDwords<loadW / dwordN>(rowPtr);
            block.template select<BW, 1>(bh * BW) =
              dwords.template bit_cast_view<T>().template select<BW, 1>(alignW);
          }
          else
          {
            const T* rowPtr = &(*this)(c, row, 0);
            block.template select<BW, 1>(bh * BW) =
              esimd::gather<T, BW>(rowPtr, colOffsets, colMask, simd<T, BW>(0));
          }
        }
        return block;
      #endif
      }
      else
      {
        static_assert(alignW == 0, "the pixels of a blocked layout are whole dwords");
        constexpr int rowN = BW * TensorIndexer<dataType, layout>::wByteStride / int(sizeof(T));
        simd<T, rowN> rows[BH];
        loadBlock2D<BH, BW>(c, h, w, rows);
        simd<T, BH * rowN> block;
        #pragma unroll
        for (int bh = 0; bh < BH; ++bh)
          block.template select<rowN, 1>(bh * rowN) = rows[bh];
        return block;
      }
    }

    // Loads the BH rows of BW pixels of a blocked layout from (h, w) like loadBlock2D, into
    // rows[first, first + BH). In place, IGC loads the pixels straight into the registers of the rows;
    // on Xe-HPG, it copies returned rows into their destination right after the loads, waiting for them.
    template<int BH, int BW, int N, int M>
    oidn_inline void loadBlock2D(int c, int h, int w, simd<T, N> (&rows)[M], int first = 0) const
    {
      static_assert(layout != TensorLayout::chw && layout != TensorLayout::hwc, "the layout must be blocked");
      constexpr int pixelN = TensorIndexer<dataType, layout>::wByteStride / sizeof(T); // elements per pixel
      static_assert(N == BW * pixelN, "invalid row size");
      static_assert(BH <= M, "too many rows");

    #if defined(OIDN_ARCH_XE2) || defined(OIDN_ARCH_XEHPC)
      constexpr int maxLoadN = 64 / int(sizeof(T));
      constexpr int loadN = (N < maxLoadN) ? N : maxLoadN; // elements per row of a 2D block load
      static_assert(N % loadN == 0, "the rows must be whole 2D block loads");
      const T* surfPtr = &(*this)(c, 0, 0);
      const uint32_t surfWidth  = this->hByteStride - 1; // bytes - 1
      const uint32_t surfHeight = uint32_t(H) - 1;       // rows - 1
      #pragma unroll
      for (int n = 0; n < N; n += loadN)
      {
        simd<T, BH * loadN> part =
          load_2d<T, loadN, BH>(surfPtr, surfWidth, surfHeight, surfWidth, w * pixelN + n, h);
        #pragma unroll
        for (int bh = 0; bh < BH; ++bh)
          rows[first + bh].template select<loadN, 1>(n) = part.template select<loadN, 1>(bh * loadN);
      }
    #else
      #pragma unroll
      for (int bh = 0; bh < BH; ++bh)
      {
        const int row = h + bh;
        if (row < 0 || row >= H)
          rows[first + bh] = 0;
        else if (w >= 0 && w + BW <= W)
          rows[first + bh] = loadBlock<N>(c, row, w);
        else
        {
          // The pixels inside the width, with predicated block loads, whose addresses and predicates
          // are computed as vectors, which is much cheaper than per pixel. The pixels are merged as
          // elements: merged as dwords, IGC compiled the whole convolution kernel to much slower code.
          constexpr int pixelDwords = pixelN * sizeof(T) / 4;
          const simd<int, BW> cols(w, 1);
          simd_mask<BW> colMask = (cols >= 0) & (cols < W);
          const simd<uintptr_t, BW> addrs =
            reinterpret_cast<uintptr_t>(ptr) + this->getByteOffset(c, row, cols);
          #pragma unroll
          for (int bw = 0; bw < BW; ++bw)
          {
            const uint32_t* pixelPtr = reinterpret_cast<const uint32_t*>(uintptr_t(addrs[bw]));
            simd_mask<1> pred = colMask.template select<1, 1>(bw);
            simd<uint32_t, pixelDwords> dwords = lsc_block_load<uint32_t, pixelDwords>(pixelPtr, pred);
            simd<T, pixelN> pixel(0);
            pixel.merge(dwords.template bit_cast_view<T>(), simd_mask<pixelN>(pred[0]));
            rows[first + bh].template select<pixelN, 1>(bw * pixelN) = pixel;
          }
        }
      }
    #endif
    }

    // Stores a BH x BW block of pixels to channel c at (h, w), dropping the pixels past the tensor. In a
    // blocked layout, the pixels are the channel block from c. In chw, w and the padded width must be
    // multiples of BW, so that a block is either inside the padded width or entirely past it.
    // On Xe2 and Xe-HPC, the whole padded plane of the channel (block) is the surface of 2D block
    // stores of up to 64 bytes per row, which need a 64-byte aligned base, rows of at least 64 bytes
    // and a multiple of 16, and a 4-byte aligned X: the plane alignment and rows of a multiple of 64
    // bytes (chw) or of at least 2 pixels of 32 bytes (blocked) guarantee the first three, w a multiple
    // of BW (chw) or the whole pixels (blocked) the last one. Otherwise the rows are block stores, or
    // predicated block stores of the pixels if a blocked block is not entirely inside the tensor.
    template<int BH, int BW, int N>
    oidn_inline void storeBlock2D(int c, int h, int w, simd<T, N> block) const
    {
      static_assert(layout != TensorLayout::hwc, "the pixels of a channel must be contiguous");
      using Indexer = TensorIndexer<dataType, layout>;
      constexpr bool blocked = (layout != TensorLayout::chw);
      constexpr int pixelN = Indexer::wByteStride / sizeof(T); // elements per pixel
      constexpr int rowN   = BW * pixelN;
      static_assert(N == BH * rowN, "invalid block size");
      static_assert(rowN * sizeof(T) % 4 == 0, "the block rows must be whole dwords");
      static_assert(!blocked || Indexer::wByteStride % 32 == 0, "the pixels must be a multiple of 32 bytes");

    #if defined(OIDN_ARCH_XE2) || defined(OIDN_ARCH_XEHPC)
      constexpr int maxStoreN = 64 / int(sizeof(T));
      constexpr int storeN = (rowN < maxStoreN) ? rowN : maxStoreN; // elements per row of a 2D block store
      static_assert(rowN % storeN == 0, "the block rows must be whole 2D block stores");
      T* surfPtr = &(*this)(c, 0, 0);
      const uint32_t surfWidth  = this->hByteStride - 1; // bytes - 1
      const uint32_t surfHeight = uint32_t(H) - 1;       // rows - 1
      if constexpr (storeN == rowN)
        store_2d<T, rowN, BH>(surfPtr, surfWidth, surfHeight, surfWidth, w * pixelN, h, block);
      else
      {
        #pragma unroll
        for (int n = 0; n < rowN; n += storeN)
        {
          simd<T, BH * storeN> part;
          #pragma unroll
          for (int bh = 0; bh < BH; ++bh)
            part.template select<storeN, 1>(bh * storeN) = block.template select<storeN, 1>(bh * rowN + n);
          store_2d<T, storeN, BH>(surfPtr, surfWidth, surfHeight, surfWidth, w * pixelN + n, h, part);
        }
      }
    #else
      if constexpr (!blocked)
      {
        if (w >= W)
          return;
        #pragma unroll
        for (int bh = 0; bh < BH; ++bh)
        {
          if (h + bh < H)
            storeBlock(c, h + bh, w, simd<T, rowN>(block.template select<rowN, 1>(bh * rowN)));
        }
      }
      // One branch per block, outside the loops over the rows, lets IGC merge those of consecutive
      // stores
      else if ((h + BH <= H) & (w + BW <= W))
      {
        #pragma unroll
        for (int bh = 0; bh < BH; ++bh)
          storeBlock(c, h + bh, w, simd<T, rowN>(block.template select<rowN, 1>(bh * rowN)));
      }
      else
      {
        // The pixels are stored with predicated block stores, whose addresses and predicates are
        // computed as vectors, which is much cheaper than per pixel
        constexpr int pixelDwords = pixelN * sizeof(T) / 4;
        const simd<int, BW> cols(w, 1);
        #pragma unroll
        for (int bh = 0; bh < BH; ++bh)
        {
          simd<T, rowN> row = block.template select<rowN, 1>(bh * rowN);
          simd_mask<BW> mask = (cols < W) & simd_mask<BW>(h + bh < H);
          const simd<uintptr_t, BW> addrs =
            reinterpret_cast<uintptr_t>(ptr) + this->getByteOffset(c, h + bh, cols);
          auto dwords = row.template bit_cast_view<uint32_t>();
          #pragma unroll
          for (int bw = 0; bw < BW; ++bw)
          {
            uint32_t* pixelPtr = reinterpret_cast<uint32_t*>(uintptr_t(addrs[bw]));
            simd<uint32_t, pixelDwords> pixel = dwords.template select<pixelDwords, 1>(bw * pixelDwords);
            lsc_block_store<uint32_t, pixelDwords>(pixelPtr, pixel, mask.template select<1, 1>(bw));
          }
        }
      }
    #endif
    }
  #endif
  };

  template<DataType dataType, TensorLayout layout>
  struct TensorAccessor4D : TensorIndexer<dataType, layout>
  {
    using T = typename StorageTypeOf<dataType>::Type; // element the accessor yields

    oidn_global char* ptr;
    int O, I, H, W; // padded dimensions

    TensorAccessor4D() = default;

    oidn_host_device_inline TensorAccessor4D(oidn_global void* data, int O, int I, int H, int W)
      : TensorIndexer<dataType, layout>(O, I, H, W),
        ptr(static_cast<oidn_global char*>(data)), O(O), I(I), H(H), W(W) {}

    oidn_host_device_inline oidn_global T& operator ()(int o, int i, int h, int w) const
    {
      return *reinterpret_cast<oidn_global T*>(ptr + this->getByteOffset(o, i, h, w));
    }

  #if defined(OIDN_COMPILE_SYCL)
    // Loads the N elements that are contiguous from (o, i, h, w) with block loads. They must be inside
    // the tensor, and their address 4-byte aligned, or 8-byte aligned if they are more than 256 bytes
    // (see getBlockDwords).
    template<int N>
    oidn_inline simd<T, N> loadBlock(int o, int i, int h, int w) const
    {
      static_assert(N * sizeof(T) % 4 == 0, "the block must be whole dwords");
      const uint32_t* blockPtr = reinterpret_cast<const uint32_t*>(&(*this)(o, i, h, w));
      simd<uint32_t, N * sizeof(T) / 4> dwords = loadDwords<N * sizeof(T) / 4>(blockPtr);
      return dwords.template bit_cast_view<T>();
    }
  #endif
  };

OIDN_NAMESPACE_END