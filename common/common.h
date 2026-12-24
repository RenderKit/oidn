// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "oidn_utils.h" // must be included before platform.h
#include "platform.h"

OIDN_NAMESPACE_BEGIN

  // Synchronization mode for operations
  enum class SyncMode
  {
    Blocking,
    Async
  };

  template<typename T>
  struct DataTypeOf;

  template<> struct DataTypeOf<void>    { static constexpr DataType value = DataType::Undefined; };
  template<> struct DataTypeOf<uint8_t> { static constexpr DataType value = DataType::UInt8; };
  template<> struct DataTypeOf<int8_t>  { static constexpr DataType value = DataType::Int8; };
  template<> struct DataTypeOf<half>    { static constexpr DataType value = DataType::Float16; };
  template<> struct DataTypeOf<float>   { static constexpr DataType value = DataType::Float32; };

  // The type the elements of a data type are stored as
  template<DataType dataType> struct StorageTypeOf;
  template<> struct StorageTypeOf<DataType::UInt8>   { using Type = uint8_t; };
  template<> struct StorageTypeOf<DataType::Int8>    { using Type = int8_t;  };
  template<> struct StorageTypeOf<DataType::Float16> { using Type = half;    };
  template<> struct StorageTypeOf<DataType::Float32> { using Type = float;   };

  // Returns the size of a data type in bytes
  size_t getDataTypeSize(DataType dataType);

  // Returns the data type of a format
  DataType getFormatDataType(Format format);

  // Returns the number of channels in a format
  int getFormatNumChannels(Format format, bool includePadding = false);

  // Makes a format from a data type and number of channels
  Format makeFormat(DataType dataType, int numChannels, bool aligned = false);

  // A format mnemonic parsed into its parts: the element type, an optional channel count
  // (0 = not specified) and whether the 3-channel form is the 16-byte aligned one. The grammar is
  //   (float|f|half|h) [1|2|3|4] [a]
  // so every mnemonic printed by operator << above parses back to the same format. Callers decide
  // what an unspecified channel count means, because that differs between tools.
  struct FormatSpec
  {
    DataType dataType    = DataType::Undefined;
    int      numChannels = 0;    // 0 = not specified by the mnemonic
    bool     aligned     = true; // only meaningful for 3 channels
  };

  // Throws std::runtime_error with a usable message if the mnemonic is not valid.
  FormatSpec parseFormatSpec(const std::string& str);

OIDN_NAMESPACE_END