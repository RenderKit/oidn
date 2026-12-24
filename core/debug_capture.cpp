// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "debug_capture.h"
#include "engine.h"
#include "common/image_io_exr.h"
#include "nlohmann/json.hpp"
#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <locale>

OIDN_NAMESPACE_BEGIN

  std::unique_ptr<DebugCapture> DebugCapture::create(Device* device)
  {
    const char* value = std::getenv("OIDN_DEBUG_TEMPORAL_CAPTURE");
    if (!value)
      return nullptr;

    size_t capacity = 0;
    if (!*value)
      throw Exception(Error::InvalidArgument, "OIDN_DEBUG_TEMPORAL_CAPTURE must be a non-negative frame count");
    for (const char* p = value; *p; ++p)
    {
      if (*p < '0' || *p > '9' ||
          capacity > (std::numeric_limits<size_t>::max() - (*p - '0')) / 10)
        throw Exception(Error::InvalidArgument, "OIDN_DEBUG_TEMPORAL_CAPTURE must be a non-negative frame count");
      capacity = capacity * 10 + (*p - '0');
    }
    if (capacity == 0)
      return nullptr;

    const char* path = std::getenv("OIDN_DEBUG_TEMPORAL_CAPTURE_PATH");
    return std::unique_ptr<DebugCapture>(new DebugCapture(device, capacity,
      path && *path ? std::filesystem::u8path(path) : std::filesystem::path(".")));
  }

  DebugCapture::DebugCapture(Device* device, size_t capacity, const std::filesystem::path& path)
    : device(device), capacity(capacity), path(path) {}

  void DebugCapture::resize(size_t frameByteSize)
  {
    size_t requiredStride = frameByteSize;
    size_t largestSlot = next;
    if (buffer && frameByteSize < frameByteStride)
    {
      // Reconsider shrinking only when overwriting the newest largest frame.
      if (next != largest)
        return;
      for (size_t i = 1; i < frames.size(); ++i)
      {
        const size_t slot = (next + i) % frames.size();
        if (frames[slot].complete && frames[slot].byteSize >= requiredStride)
        {
          requiredStride = frames[slot].byteSize;
          largestSlot = slot;
        }
      }
      if (requiredStride == frameByteSize)
        largestSlot = next;
    }
    if (buffer && requiredStride == frameByteStride)
    {
      largest = largestSlot;
      return;
    }
    if (!isMulSafe(requiredStride, capacity))
      throw Exception(Error::OutOfMemory, "temporal capture ring buffer is too large");
    const size_t totalByteSize = requiredStride * capacity;
    if (device->isVerbose(2))
      std::cout << "Allocating temporal capture ring buffer: " << capacity << " frames, "
                << totalByteSize << " bytes total" << std::endl;

    // Resize the entire ring while preserving snapshots that will remain after this frame.
    if (buffer)
      device->waitAndThrow();
    auto newBuffer = device->getEngine()->newBuffer(totalByteSize, Storage::Host);
    for (size_t i = 0; i < frames.size(); ++i)
      if (frames[i].complete && i != next)
        std::memcpy(static_cast<char*>(newBuffer->getHostPtr()) + i * requiredStride,
                    static_cast<const char*>(buffer->getHostPtr()) + i * frameByteStride,
                    frames[i].byteSize);
    frames.resize(capacity);
    for (auto& frame : frames)
      frame.inputs.reserve(inputs.size());
    buffer = std::move(newBuffer);
    frameByteStride = requiredStride;
    largest = largestSlot;
    frames[next].complete = false;
  }

  DebugCapture::~DebugCapture()
  {
    try
    {
      if (!frames.empty())
      {
        device->waitAndThrow();
        dump();
      }
    }
    catch (const std::exception& e)
    {
      // Filter destruction holds the device lock; report through the deferred error path.
      try
      {
        const std::string message = std::string("temporal input capture: ") + e.what();
        device->printError(message);
        device->setAsyncError(Error::Unknown, message);
      }
      catch (...) {}
    }
  }

  void DebugCapture::submit(const Params& params,
                            std::initializer_list<std::pair<const char*, const Image*>> images)
  {
    if (sequencePending)
    {
      device->printDebug("Temporal input capture sequence started: " + std::to_string(sequence));
      sequencePending = false;
    }

    // Keep original formats and strides; conversion and file I/O happen only during destruction.
    // Host allocations remain in system RAM and can be reused for direct asynchronous readback.
    sortedImages.clear();
    for (const auto& image : images)
    {
      if (image.second && image.second->isTexture())
        throw Exception(Error::InvalidOperation, "temporal capture does not support texture images");
      if (image.second)
        sortedImages.push_back(image);
    }

    // Offsets within a buffer, or absolute addresses for shared pointers.
    auto getOffset = [](const Image* image) -> size_t
    {
      return image->getBuffer() ? image->getByteOffset() : reinterpret_cast<uintptr_t>(image->getPtr());
    };
    std::sort(sortedImages.begin(), sortedImages.end(), [&](const auto& a, const auto& b)
    {
      if (a.second->getBuffer() != b.second->getBuffer())
        return std::less<Buffer*>()(a.second->getBuffer(), b.second->getBuffer());
      return getOffset(a.second) < getOffset(b.second);
    });

    inputs.resize(sortedImages.size());
    readbacks.clear();
    size_t frameByteSize = 0;
    for (size_t first = 0; first < sortedImages.size(); )
    {
      const Image* image = sortedImages[first].second;
      const size_t begin = getOffset(image);
      size_t end = begin + image->getByteSize();
      size_t last = first + 1;
      // Interleaved AOVs share one readback of their overlapping byte spans.
      while (last < sortedImages.size())
      {
        const Image* other = sortedImages[last].second;
        if (other->getBuffer() != image->getBuffer() || getOffset(other) >= end)
          break;
        end = std::max(end, getOffset(other) + other->getByteSize());
        ++last;
      }
      if (!isAddSafe(frameByteSize, end - begin))
        throw Exception(Error::OutOfMemory, "temporal capture frame is too large");
      for (size_t i = first; i < last; ++i)
      {
        auto& input = inputs[i];
        input.aov = sortedImages[i].first;
        input.desc = sortedImages[i].second->getDesc();
        input.byteOffset = frameByteSize + (getOffset(sortedImages[i].second) - begin);
      }
      readbacks.emplace_back(image, end - begin);
      frameByteSize += end - begin;
      first = last;
    }

    resize(frameByteSize);
    // One wait per full ring protects all slots being reused, including asynchronous executions.
    if (index > 0 && next == 0)
      device->waitAndThrow();
    Frame& frame = frames[next];
    frame.complete = false;
    frame.byteSize = frameByteSize;
    frame.index = index++;
    frame.sequence = sequence;
    frame.params = params;
    frame.inputs = inputs;
    auto* dst = static_cast<char*>(buffer->getHostPtr()) + next * frameByteStride;
    next = (next + 1) % capacity;

    device->submitBarrier();
    for (const auto& [image, byteSize] : readbacks)
    {
      if (auto* srcBuffer = image->getBuffer())
        srcBuffer->read(image->getByteOffset(), byteSize, dst, SyncMode::Async);
      else
        device->getEngine()->submitUSMCopy(dst, image->getPtr(), byteSize);
      dst += byteSize;
    }
    device->submitBarrier();
    frame.complete = true;
  }

  // Preserve non-finite parameter values without producing invalid JSON.
  static nlohmann::json jsonFloat(float value)
  {
    if (std::isnan(value)) return "NaN";
    if (std::isinf(value)) return value > 0 ? "Infinity" : "-Infinity";
    return value;
  }

  void DebugCapture::saveMetadata(const std::filesystem::path& path, const Params& params)
  {
    nlohmann::json metadata = {
      {"exposure", params.exposure ? jsonFloat(*params.exposure) : nullptr},
      {"jitterOffset", {jsonFloat(params.jitterOffset[0]), jsonFloat(params.jitterOffset[1])}},
      {"motionScale", {jsonFloat(params.motionScale[0]), jsonFloat(params.motionScale[1])}},
      {"cameraAspectRatio", jsonFloat(params.aspectRatio)}
    };
    if (params.nearZ)
      metadata["cameraNear"] = jsonFloat(*params.nearZ);
    if (params.farZ)
      metadata["cameraFar"] = *params.farZ == std::numeric_limits<float>::infinity() ? nullptr
                                                                                     : jsonFloat(*params.farZ);
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path);
    file << metadata.dump(2) << '\n';
    file.close();
  }

  // Loads a captured channel value
  static float loadValue(const char* src, DataType dataType)
  {
    if (dataType == DataType::Float16)
    {
      int16_t halfValue;
      std::memcpy(&halfValue, src, sizeof(halfValue));
      return half_to_float(halfValue);
    }
    else
    {
      float value;
      std::memcpy(&value, src, sizeof(value));
      return value;
    }
  }

  // Saves non-inverted hardware depth as the inverted hardware depth of hwz captures (1 - depth), in
  // FP32 like the conversion in the filter
  static void saveInvertedDepth(const std::filesystem::path& path, const char* data, const ImageDesc& desc)
  {
    const int W = desc.getW();
    const int H = desc.getH();
    std::vector<float> values(size_t(W) * H);
    for (int h = 0; h < H; ++h)
    {
      for (int w = 0; w < W; ++w)
      {
        const char* src = data + h * desc.hByteStride + w * desc.wByteStride;
        values[size_t(h) * W + w] = 1.f - loadValue(src, desc.getDataType());
      }
    }
    saveImageEXR(path, values.data(), W, H, 1, DataType::Float32, sizeof(float), W * sizeof(float));
  }

  void DebugCapture::dump()
  {
    const auto count = std::count_if(frames.begin(), frames.end(), [](const Frame& frame) { return frame.complete; });
    if (count == 0)
      return;
    device->printDebug("Temporal input capture dump started: " + std::to_string(count) +
                       " frames");
    std::filesystem::create_directories(path);
    auto id = std::chrono::system_clock::now().time_since_epoch().count();
    std::filesystem::path directory;
    std::string base;
    std::optional<uint64_t> dumpedSequence;
    int frameIndexWidth = 1;

    for (size_t i = 0; i < frames.size(); ++i)
    {
      const size_t frameSlot = (next + i) % frames.size();
      const auto& frame = frames[frameSlot];
      if (!frame.complete)
        continue;
      if (dumpedSequence != frame.sequence)
      {
        do
        {
          std::ostringstream name;
          name.imbue(std::locale::classic());
          name << "oidn_capture_" << std::hex << id++;
          base = name.str();
          directory = path / base;
        } while (!std::filesystem::create_directory(directory)); // atomically reserve a unique name
        device->printDebug("Temporal input capture dumping sequence to: " + directory.u8string());
        dumpedSequence = frame.sequence;
        uint64_t lastFrameIndex = frame.index;
        for (size_t j = i + 1; j < frames.size(); ++j)
        {
          const auto& otherFrame = frames[(next + j) % frames.size()];
          if (!otherFrame.complete)
            continue;
          if (otherFrame.sequence != frame.sequence)
            break;
          lastFrameIndex = otherFrame.index;
        }
        frameIndexWidth = int(std::to_string(lastFrameIndex).size());
      }
      std::ostringstream suffix;
      suffix.imbue(std::locale::classic());
      suffix << "." << std::setfill('0') << std::setw(frameIndexWidth) << frame.index;
      const auto* frameData = static_cast<const char*>(buffer->getHostPtr()) + frameSlot * frameByteStride;
      Params params = frame.params;
      for (const auto& input : frame.inputs)
      {
        const auto filename = directory / (base + "." + input.aov + suffix.str() + ".exr");
        if (std::strcmp(input.aov, "exposure") == 0) // 1x1 image, saved with the parameters
          params.exposure = loadValue(frameData + input.byteOffset, input.desc.getDataType());
        else if (std::strcmp(input.aov, "hwz") == 0 && !params.invertedDepth)
          saveInvertedDepth(filename, frameData + input.byteOffset, input.desc);
        else
          saveImageEXR(filename, frameData + input.byteOffset, input.desc.getW(), input.desc.getH(),
                       input.desc.getC(), input.desc.getDataType(),
                       input.desc.wByteStride, input.desc.hByteStride);
      }
      saveMetadata(directory / (base + suffix.str() + ".json"), params);
    }
    device->printDebug("Temporal input capture dump finished");
  }

OIDN_NAMESPACE_END
