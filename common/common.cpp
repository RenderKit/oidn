// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "common.h"

OIDN_NAMESPACE_BEGIN

  size_t getDataTypeSize(DataType dataType)
  {
    switch (dataType)
    {
    case DataType::UInt8:   return 1;
    case DataType::Int8:    return 1;
    case DataType::Float16: return sizeof(int16_t);
    case DataType::Float32: return sizeof(float);
    default:
      throw std::invalid_argument("invalid data type");
    }
  }

  DataType getFormatDataType(Format format)
  {
    switch (format)
    {
    case Format::Undefined:
      return DataType::Undefined;
    case Format::Float:
    case Format::Float2:
    case Format::Float3:
    case Format::Float3Aligned:
    case Format::Float4:
      return DataType::Float32;
    case Format::Half:
    case Format::Half2:
    case Format::Half3:
    case Format::Half3Aligned:
    case Format::Half4:
      return DataType::Float16;
    default:
      throw std::invalid_argument("invalid format");
    }
  }

  int getFormatNumChannels(Format format, bool includePadding)
  {
    switch (format)
    {
    case Format::Undefined:
      return 0;
    case Format::Float:
    case Format::Half:
      return 1;
    case Format::Float2:
    case Format::Half2:
      return 2;
    case Format::Float3:
    case Format::Half3:
      return 3;
    case Format::Float3Aligned:
    case Format::Half3Aligned:
      return includePadding ? 4 : 3;
    case Format::Float4:
    case Format::Half4:
      return 4;
    default:
      throw std::invalid_argument("invalid format");
    }
  }

  FormatSpec parseFormatSpec(const std::string& str)
  {
    std::string s = str;
    for (char& c : s) c = char(tolower(c));

    FormatSpec spec;
    size_t pos = 0;
    if      (s.compare(0, 5, "float") == 0) { spec.dataType = DataType::Float32; pos = 5; }
    else if (s.compare(0, 4, "half")  == 0) { spec.dataType = DataType::Float16; pos = 4; }
    else if (s.compare(0, 1, "f")     == 0) { spec.dataType = DataType::Float32; pos = 1; }
    else if (s.compare(0, 1, "h")     == 0) { spec.dataType = DataType::Float16; pos = 1; }
    else
      throw std::runtime_error("invalid data type: '" + str + "'");

    if (pos < s.size() && s[pos] >= '1' && s[pos] <= '4')
      spec.numChannels = s[pos++] - '0';

    if (pos < s.size() && s[pos] == 'a')
    {
      // The aligned form exists only for 3 channels: the 1/2/4-channel formats are already
      // naturally packed, so accepting "a" there would silently mean nothing.
      if (spec.numChannels != 0 && spec.numChannels != 3)
        throw std::runtime_error("only the 3-channel format has an aligned form: '" + str + "'");
      ++pos;
    }
    else if (spec.numChannels != 0 && spec.numChannels != 3)
      spec.aligned = false; // irrelevant, but keep it honest for 1/2/4 channels
    else if (spec.numChannels == 3)
      spec.aligned = false; // an explicit "3" without "a" is the packed form

    if (pos != s.size())
      throw std::runtime_error("invalid data type: '" + str + "'");

    return spec;
  }

  Format makeFormat(DataType dataType, int numChannels, bool aligned)
  {
    if (dataType == DataType::Undefined)
      return Format::Undefined;

    switch (dataType)
    {
    case DataType::Float16:
      switch (numChannels)
      {
      case 1: return Format::Half;
      case 2: return Format::Half2;
      case 3: return aligned ? Format::Half3Aligned : Format::Half3;
      case 4: return Format::Half4;
      default:
        throw std::invalid_argument("invalid number of channels");
      }
    case DataType::Float32:
      switch (numChannels)
      {
      case 1: return Format::Float;
      case 2: return Format::Float2;
      case 3: return aligned ? Format::Float3Aligned : Format::Float3;
      case 4: return Format::Float4;
      default:
        throw std::invalid_argument("invalid number of channels");
      }
    default:
      throw std::invalid_argument("unsupported format data type");
    }
  }

OIDN_NAMESPACE_END