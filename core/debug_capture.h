// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "image.h"
#include <filesystem>
#include <optional>

OIDN_NAMESPACE_BEGIN

  // Filter-owned ring of asynchronous input snapshots in host memory.
  class DebugCapture
  {
  public:
    struct Params
    {
      std::optional<float> exposure;
      std::array<float, 2> jitterOffset = {0.f, 0.f};
      std::array<float, 2> motionScale = {1.f, 1.f};
      std::optional<float> nearZ;
      std::optional<float> farZ;
      float aspectRatio = 1.f;
      bool invertedDepth = false; // the hardware depth is inverted (hwz is always saved inverted)
    };

    static std::unique_ptr<DebugCapture> create(Device* device);
    ~DebugCapture();

    void reset() { ++sequence; sequencePending = true; }
    void submit(const Params& params,
                std::initializer_list<std::pair<const char*, const Image*>> images);

  private:
    DebugCapture(Device* device, size_t capacity, const std::filesystem::path& path);

    struct Input
    {
      const char* aov = nullptr;
      ImageDesc desc;
      size_t byteOffset = 0;
    };

    struct Frame
    {
      std::vector<Input> inputs;
      size_t byteSize = 0;
      uint64_t index = 0;
      uint64_t sequence = 0;
      Params params;
      bool complete = false;
    };

    static void saveMetadata(const std::filesystem::path& path, const Params& params);
    void resize(size_t frameByteSize);
    void dump();

    Device* device;
    size_t capacity;
    size_t frameByteStride = 0;
    std::filesystem::path path;
    Ref<Buffer> buffer;
    std::vector<Frame> frames;
    std::vector<std::pair<const char*, const Image*>> sortedImages;
    std::vector<std::pair<const Image*, size_t>> readbacks;
    std::vector<Input> inputs;
    size_t next = 0;
    size_t largest = 0; // newest slot with the largest byte size
    uint64_t index = 0;
    uint64_t sequence = 0;
    bool sequencePending = true;
  };

OIDN_NAMESPACE_END
