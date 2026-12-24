// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common/common.h"

OIDN_NAMESPACE_BEGIN

  // Tensor memory layout
  enum class TensorLayout
  {
    Undefined,

    x,

    chw,
    Chw8c,  // blocked
    Chw16c, // blocked
    Chw32c, // blocked

    oihw,
    OIhw8i8o,       // blocked
    OIhw16i16o,     // blocked
    OIhw32i32o,     // blocked
    OIhw2o8i8o2i,   // blocked (Xe-HPG DPAS, FP16/BF16)
    OIhw8i16o2i,    // blocked (Xe2/Xe-HPC DPAS, FP16/BF16)
    OIhw2o16i16o2i, // blocked (AMX-FP16)
    OIhw4o8i8o4i,   // blocked (Xe-HPG DPAS, INT8)
    OIhw2o8i16o4i,  // blocked (Xe2/Xe-HPC DPAS, INT8)
    IOhw8i8o,       // blocked
    IOhw16i16o,     // blocked

    hwc,
    ohwi,
  };

  // -----------------------------------------------------------------------------------------------

  template<TensorLayout layout>
  struct TensorLayoutTraits;

  template<>
  struct TensorLayoutTraits<TensorLayout::x>
  {
    template<typename T>
    struct Indexer
    {
      static constexpr oidn_constant uint32_t xByteStride = sizeof(T);

      // Never accessed. Without it the indexer would be an empty base class, which accessors place at
      // offset 0 (EBO): that moves their ptr member, shrinks TensorAccessor1D from 24 to 16 bytes, and
      // shifts the kernel arguments that follow it, for which IGC generates measurably slower code
      char reserved;

      Indexer() = default;

      oidn_host_device_inline uint32_t getByteOffset(int x) const
      {
        return uint32_t(x) * xByteStride;
      }
    };
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::chw>
  {
    template<typename T>
    struct Indexer
    {
      static constexpr oidn_constant uint32_t wByteStride = sizeof(T);
      uint32_t hByteStride;
      uint32_t cByteStride;

      Indexer() = default;

      oidn_host_device_inline Indexer(int C, int H, int W)
      {
        hByteStride = uint32_t(W) * wByteStride;
        cByteStride = uint32_t(H) * hByteStride;
      }

      oidn_host_device_inline uint32_t getByteOffset(int c, int h, int w) const
      {
        return uint32_t(c) * cByteStride +
               uint32_t(h) * hByteStride +
               uint32_t(w) * wByteStride;
      }

    #if defined(OIDN_COMPILE_SYCL)
      template<int BW>
      oidn_inline simd<uint32_t, BW> getByteOffset(int c, int h, simd<int, BW> w) const
      {
        return uint32_t(c) * cByteStride +
               uint32_t(h) * hByteStride +
               simd<uint32_t, BW>(w) * wByteStride;
      }

      template<int BW>
      oidn_inline simd<uint32_t, BW> getByteOffset(int c, simd<int, BW> h, simd<int, BW> w) const
      {
        return uint32_t(c) * cByteStride +
               simd<uint32_t, BW>(h) * hByteStride +
               simd<uint32_t, BW>(w) * wByteStride;
      }
    #endif
    };
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::hwc>
  {
    template<typename T>
    struct Indexer
    {
      static constexpr oidn_constant uint32_t cByteStride = sizeof(T);
      uint32_t wByteStride;
      uint32_t hByteStride;

      Indexer() = default;

      oidn_host_device_inline Indexer(int C, int H, int W)
      {
        wByteStride = uint32_t(C) * cByteStride;
        hByteStride = uint32_t(W) * wByteStride;
      }

      oidn_host_device_inline uint32_t getByteOffset(int c, int h, int w) const
      {
        return uint32_t(c) * cByteStride +
               uint32_t(h) * hByteStride +
               uint32_t(w) * wByteStride;
      }

    #if defined(OIDN_COMPILE_SYCL)
      template<int BW>
      oidn_inline simd<uint32_t, BW> getByteOffset(int c, int h, simd<int, BW> w) const
      {
        return uint32_t(c) * cByteStride +
               uint32_t(h) * hByteStride +
               simd<uint32_t, BW>(w) * wByteStride;
      }

      template<int BW>
      oidn_inline simd<uint32_t, BW> getByteOffset(int c, simd<int, BW> h, simd<int, BW> w) const
      {
        return uint32_t(c) * cByteStride +
               simd<uint32_t, BW>(h) * hByteStride +
               simd<uint32_t, BW>(w) * wByteStride;
      }
    #endif
    };
  };

  struct TensorLayoutTraitsChwBc
  {
    // Xe2+ 2D block loads/stores address a C plane as a surface whose base must be 64-byte aligned,
    // so the planes are spaced by a multiple of this within an equally aligned allocation
    static constexpr oidn_constant uint32_t CByteAlignment = 64;
  };
  static_assert(memoryAlignment % TensorLayoutTraitsChwBc::CByteAlignment == 0,
                "tensor allocations must keep the C planes aligned");

  // Blocked CHW
  template<typename T, int B>
  struct TensorIndexerChwBc
  {
    static constexpr oidn_constant int BC = B; // BC = block channels (channels per block)

    static constexpr oidn_constant uint32_t cByteStride = sizeof(T);
    static constexpr oidn_constant uint32_t wByteStride = B * cByteStride;
    uint32_t hByteStride;
    uint32_t CByteStride;

    TensorIndexerChwBc() = default;

    oidn_host_device_inline TensorIndexerChwBc(int C, int H, int W)
    {
      hByteStride = uint32_t(W) * wByteStride;
      CByteStride = round_up(uint32_t(H) * hByteStride, TensorLayoutTraitsChwBc::CByteAlignment);
    }

    oidn_host_device_inline uint32_t getByteOffset(int c, int h, int w) const
    {
      return uint32_t(c / B) * CByteStride +
             uint32_t(h)     * hByteStride +
             uint32_t(w)     * wByteStride +
             uint32_t(c % B) * cByteStride;
    }

  #if defined(OIDN_COMPILE_SYCL)
    template<int BW>
    oidn_inline simd<uint32_t, BW> getByteOffset(int c, int h, simd<int, BW> w) const
    {
      return uint32_t(c / B) * CByteStride +
             uint32_t(h)     * hByteStride +
             simd<uint32_t, BW>(w) * wByteStride +
             uint32_t(c % B) * cByteStride;
    }
  #endif
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::Chw8c>
  {
    template<typename T>
    using Indexer = TensorIndexerChwBc<T, 8>;
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::Chw16c>
  {
    template<typename T>
    using Indexer = TensorIndexerChwBc<T, 16>;
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::Chw32c>
  {
    template<typename T>
    using Indexer = TensorIndexerChwBc<T, 32>;
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::oihw>
  {
    template<typename T>
    struct Indexer
    {
      static constexpr oidn_constant uint32_t wByteStride = sizeof(T);
      uint32_t hByteStride;
      uint32_t iByteStride;
      uint32_t oByteStride;

      Indexer() = default;

      oidn_host_device_inline Indexer(int O, int I, int H, int W)
      {
        hByteStride = uint32_t(W) * wByteStride;
        iByteStride = uint32_t(H) * hByteStride;
        oByteStride = uint32_t(I) * iByteStride;
      }

      oidn_host_device_inline uint32_t getByteOffset(int o, int i, int h, int w) const
      {
        return uint32_t(o) * oByteStride +
               uint32_t(i) * iByteStride +
               uint32_t(h) * hByteStride +
               uint32_t(w) * wByteStride;
      }
    };
  };

  template<typename T, int B>
  struct TensorIndexerOIhwBiBo
  {
    static constexpr oidn_constant int BC = B; // BC = block channels (channels per block)

    static constexpr oidn_constant uint32_t BoByteStride = sizeof(T);
    static constexpr oidn_constant uint32_t BiByteStride = B * BoByteStride;
    static constexpr oidn_constant uint32_t wByteStride  = B * BiByteStride;
    uint32_t hByteStride;
    uint32_t IByteStride;
    uint32_t OByteStride;

    TensorIndexerOIhwBiBo() = default;

    oidn_host_device_inline TensorIndexerOIhwBiBo(int O, int I, int H, int W)
    {
      hByteStride = uint32_t(W)     * wByteStride;
      IByteStride = uint32_t(H)     * hByteStride;
      OByteStride = uint32_t(I / B) * IByteStride;
    }

    oidn_host_device_inline uint32_t getByteOffset(int o, int i, int h, int w) const
    {
      return uint32_t(o / B) * OByteStride  +
             uint32_t(i / B) * IByteStride  +
             uint32_t(h)     * hByteStride  +
             uint32_t(w)     * wByteStride  +
             uint32_t(i % B) * BiByteStride +
             uint32_t(o % B) * BoByteStride;
    }
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::OIhw8i8o>
  {
    template<typename T>
    using Indexer = TensorIndexerOIhwBiBo<T, 8>;
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::OIhw16i16o>
  {
    template<typename T>
    using Indexer = TensorIndexerOIhwBiBo<T, 16>;
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::OIhw32i32o>
  {
    template<typename T>
    using Indexer = TensorIndexerOIhwBiBo<T, 32>;
  };

  template<typename T, int B>
  struct TensorIndexerIOhwBiBo
  {
    static constexpr oidn_constant int BC = B; // BC = block channels (channels per block)

    static constexpr oidn_constant uint32_t BoByteStride = sizeof(T);
    static constexpr oidn_constant uint32_t BiByteStride = B * BoByteStride;
    static constexpr oidn_constant uint32_t wByteStride  = B * BiByteStride;
    uint32_t hByteStride;
    uint32_t OByteStride;
    uint32_t IByteStride;

    TensorIndexerIOhwBiBo() = default;

    oidn_host_device_inline TensorIndexerIOhwBiBo(int O, int I, int H, int W)
    {
      hByteStride = uint32_t(W)     * wByteStride;
      OByteStride = uint32_t(H)     * hByteStride;
      IByteStride = uint32_t(O / B) * OByteStride;
    }

    oidn_host_device_inline uint32_t getByteOffset(int o, int i, int h, int w) const
    {
      return uint32_t(i / B) * IByteStride  +
             uint32_t(o / B) * OByteStride  +
             uint32_t(h)     * hByteStride  +
             uint32_t(w)     * wByteStride  +
             uint32_t(i % B) * BiByteStride +
             uint32_t(o % B) * BoByteStride;
    }
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::IOhw8i8o>
  {
    template<typename T>
    using Indexer = TensorIndexerIOhwBiBo<T, 8>;
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::IOhw16i16o>
  {
    template<typename T>
    using Indexer = TensorIndexerIOhwBiBo<T, 16>;
  };

  // Blocked OIhw, four nested blocks outermost-first: Po Qi Ro Si
  template<typename T, int P, int Q, int R, int S>
  struct TensorIndexerOIhwPoQiRoSi
  {
    static_assert(P * R == Q * S, "invalid tensor layout parameters");

    static constexpr oidn_constant int B = P * R;
    static constexpr oidn_constant int BC = B; // BC = block channels (channels per block)

    static constexpr oidn_constant uint32_t SiByteStride = sizeof(T);
    static constexpr oidn_constant uint32_t RoByteStride = S * SiByteStride;
    static constexpr oidn_constant uint32_t QiByteStride = R * RoByteStride;
    static constexpr oidn_constant uint32_t PoByteStride = Q * QiByteStride;
    static constexpr oidn_constant uint32_t wByteStride  = P * PoByteStride;
    uint32_t hByteStride;
    uint32_t IByteStride;
    uint32_t OByteStride;

    TensorIndexerOIhwPoQiRoSi() = default;

    oidn_host_device_inline TensorIndexerOIhwPoQiRoSi(int O, int I, int H, int W)
    {
      hByteStride = uint32_t(W)     * wByteStride;
      IByteStride = uint32_t(H)     * hByteStride;
      OByteStride = uint32_t(I / B) * IByteStride;
    }

    oidn_host_device_inline uint32_t getByteOffset(int o, int i, int h, int w) const
    {
      return uint32_t(o / B)     * OByteStride  +
             uint32_t(i / B)     * IByteStride  +
             uint32_t(h)         * hByteStride  +
             uint32_t(w)         * wByteStride  +
             uint32_t(o % B / R) * PoByteStride +
             uint32_t(i % B / S) * QiByteStride +
             uint32_t(o % R)     * RoByteStride +
             uint32_t(i % S)     * SiByteStride;
    }
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::OIhw2o8i8o2i>
  {
    template<typename T>
    using Indexer = TensorIndexerOIhwPoQiRoSi<T, 2, 8, 8, 2>;
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::OIhw8i16o2i>
  {
    template<typename T>
    using Indexer = TensorIndexerOIhwPoQiRoSi<T, 1, 8, 16, 2>;
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::OIhw2o16i16o2i>
  {
    template<typename T>
    using Indexer = TensorIndexerOIhwPoQiRoSi<T, 2, 16, 16, 2>;
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::OIhw4o8i8o4i>
  {
    template<typename T>
    using Indexer = TensorIndexerOIhwPoQiRoSi<T, 4, 8, 8, 4>;
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::OIhw2o8i16o4i>
  {
    template<typename T>
    using Indexer = TensorIndexerOIhwPoQiRoSi<T, 2, 8, 16, 4>;
  };

  template<>
  struct TensorLayoutTraits<TensorLayout::ohwi>
  {
    template<typename T>
    struct Indexer
    {
      static constexpr oidn_constant uint32_t iByteStride = sizeof(T);
      uint32_t wByteStride;
      uint32_t hByteStride;
      uint32_t oByteStride;

      Indexer() = default;

      oidn_host_device_inline Indexer(int O, int I, int H, int W)
      {
        wByteStride = uint32_t(I) * iByteStride;
        hByteStride = uint32_t(W) * wByteStride;
        oByteStride = uint32_t(H) * hByteStride;
      }

      oidn_host_device_inline uint32_t getByteOffset(int o, int i, int h, int w) const
      {
        return uint32_t(o) * oByteStride +
               uint32_t(i) * iByteStride +
               uint32_t(h) * hByteStride +
               uint32_t(w) * wByteStride;
      }
    };
  };

  // The data type alone determines the storage type; the layout only says how the elements are
  // blocked and never implies it.
  template<DataType dataType, TensorLayout layout>
  using TensorIndexer =
    typename TensorLayoutTraits<layout>::template Indexer<typename StorageTypeOf<dataType>::Type>;

  // -----------------------------------------------------------------------------------------------

#if !defined(OIDN_COMPILE_METAL_DEVICE)
  struct TensorLayoutInfo
  {
    int rank;
    int BC; // BC = block channels: channels per block (1 if the layout is not blocked)
  };

  // Returns information about the tensor layout
  oidn_inline TensorLayoutInfo getTensorLayoutInfo(TensorLayout layout)
  {
    switch (layout)
    {
    case TensorLayout::x:
      return {1, 1};
    case TensorLayout::chw:
    case TensorLayout::hwc:
      return {3, 1};
    case TensorLayout::Chw8c:
      return {3, 8};
    case TensorLayout::Chw16c:
      return {3, 16};
    case TensorLayout::Chw32c:
      return {3, 32};
    case TensorLayout::oihw:
    case TensorLayout::ohwi:
      return {4, 1};
    case TensorLayout::IOhw8i8o:
    case TensorLayout::OIhw8i8o:
      return {4, 8};
    case TensorLayout::IOhw16i16o:
    case TensorLayout::OIhw16i16o:
    case TensorLayout::OIhw2o8i8o2i:
    case TensorLayout::OIhw8i16o2i:
      return {4, 16};
    case TensorLayout::OIhw32i32o:
    case TensorLayout::OIhw2o16i16o2i:
    case TensorLayout::OIhw4o8i8o4i:
    case TensorLayout::OIhw2o8i16o4i:
      return {4, 32};
    default:
      throw std::invalid_argument("invalid tensor layout");
    }
  }

  inline std::ostream& operator <<(std::ostream& sm, TensorLayout layout)
  {
    switch (layout)
    {
    case TensorLayout::x:              sm << "x";              break;
    case TensorLayout::chw:            sm << "chw";            break;
    case TensorLayout::Chw8c:          sm << "Chw8c";          break;
    case TensorLayout::Chw16c:         sm << "Chw16c";         break;
    case TensorLayout::Chw32c:         sm << "Chw32c";         break;
    case TensorLayout::oihw:           sm << "oihw";           break;
    case TensorLayout::OIhw8i8o:       sm << "OIhw8i8o";       break;
    case TensorLayout::OIhw16i16o:     sm << "OIhw16i16o";     break;
    case TensorLayout::OIhw32i32o:     sm << "OIhw32i32o";     break;
    case TensorLayout::OIhw2o8i8o2i:   sm << "OIhw2o8i8o2i";   break;
    case TensorLayout::OIhw8i16o2i:    sm << "OIhw8i16o2i";    break;
    case TensorLayout::OIhw2o16i16o2i: sm << "OIhw2o16i16o2i"; break;
    case TensorLayout::OIhw4o8i8o4i:   sm << "OIhw4o8i8o4i";   break;
    case TensorLayout::OIhw2o8i16o4i:  sm << "OIhw2o8i16o4i";  break;
    case TensorLayout::IOhw8i8o:       sm << "IOhw8i8o";       break;
    case TensorLayout::IOhw16i16o:     sm << "IOhw16i16o";     break;
    case TensorLayout::hwc:            sm << "hwc";            break;
    case TensorLayout::ohwi:           sm << "ohwi";           break;
    default:                           sm << "?";              break;
    }

    return sm;
  }
#endif

OIDN_NAMESPACE_END
