// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common.h"
#include <filesystem>

OIDN_NAMESPACE_BEGIN

  // Returns interleaved pixels in RGB(A) order, or the file's channel order for other AOVs.
  std::vector<float> loadImageEXR(const std::filesystem::path& path,
                                  int& W, int& H, int& C, DataType& dataType);

  // Saves original channel values and precision from a strided host image.
  void saveImageEXR(const std::filesystem::path& path, const void* data,
                    int W, int H, int C, DataType dataType,
                    size_t wByteStride, size_t hByteStride);

OIDN_NAMESPACE_END
