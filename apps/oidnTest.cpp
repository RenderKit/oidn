// Copyright 2020 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "common/common.h"
#include "common/timer.h"
#include "utils/image_buffer.h"
#include "utils/random.h"
#include <cassert>
#include <cmath>
#include <limits>
#include <atomic>
#include <cstdlib>
#include <optional>
#include <string>

#define CATCH_CONFIG_RUNNER
#define CATCH_CONFIG_FAST_COMPILE

// The following are required for the correct functioning of USM!
#define CATCH_CONFIG_NO_POSIX_SIGNALS
#define CATCH_CONFIG_NO_WINDOWS_SEH

#include "catch.hpp"

#if defined(OIDN_DEVICE_D3D12)
  #include <d3d12.h>
  #include <dxgi1_6.h>
  #include <wrl/client.h>
#endif
#if defined(OIDN_TEXTURE)
  #include "utils/texture_context.h"
  #if defined(OIDN_APPS_D3D12_TEXTURES)
    #include "utils/d3d12_textures.h"
  #endif
  #if defined(OIDN_DEVICE_VULKAN)
    #include "utils/vulkan_textures.h"
  #endif
#endif
#if defined(OIDN_DEVICE_VULKAN)
  #include <vulkan/vulkan.h>
#endif

OIDN_NAMESPACE_USING

DeviceType deviceType = DeviceType::Default;
PhysicalDeviceRef physicalDevice;

DeviceRef makeDevice()
{
  DeviceRef device = physicalDevice ? physicalDevice.newDevice() : newDevice(deviceType);
  REQUIRE(bool(device));
  REQUIRE(getError() == Error::None);
  return device;
}

DeviceRef makeAndCommitDevice()
{
  DeviceRef device = makeDevice();
  device.commit();
  REQUIRE(device.getError() == Error::None);
  return device;
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("physical device", "[physical_device]")
{
  const int numDevices = getNumPhysicalDevices();
  REQUIRE(getError() == Error::None);
  REQUIRE(numDevices >= 0);

  SECTION("enumeration")
  {
    for (int i = 0; i < numDevices; ++i)
    {
      PhysicalDeviceRef physicalDevice(i);

      const DeviceType type = physicalDevice.get<DeviceType>("type");
      REQUIRE(getError() == Error::None);
      REQUIRE(type != DeviceType::Default);

      // Try invalid parameter name
      physicalDevice.get<int>("qwertyuiop");
      REQUIRE(getError() == Error::InvalidArgument);
      physicalDevice.get<int>(nullptr);
      REQUIRE(getError() == Error::InvalidArgument);

      const std::string name = physicalDevice.get<std::string>("name");
      REQUIRE(getError() == Error::None);
      REQUIRE(!name.empty());

      const bool uuidSupported = physicalDevice.get<bool>("uuidSupported");
      REQUIRE(getError() == Error::None);
      physicalDevice.get<OIDN_NAMESPACE::UUID>("uuid");
      if (uuidSupported)
        REQUIRE(getError() == Error::None);
      else
        REQUIRE(getError() == Error::InvalidArgument);

      const bool luidSupported = physicalDevice.get<bool>("luidSupported");
      REQUIRE(getError() == Error::None);

      physicalDevice.get<OIDN_NAMESPACE::LUID>("luid");
      if (luidSupported)
        REQUIRE(getError() == Error::None);
      else
        REQUIRE(getError() == Error::InvalidArgument);

      physicalDevice.get<uint32_t>("nodeMask");
      if (luidSupported)
        REQUIRE(getError() == Error::None);
      else
        REQUIRE(getError() == Error::InvalidArgument);

      const bool pciAddressSupported = physicalDevice.get<bool>("pciAddressSupported");
      REQUIRE(getError() == Error::None);
      physicalDevice.get<int>("pciDomain");
      physicalDevice.get<int>("pciBus");
      physicalDevice.get<int>("pciDevice");
      physicalDevice.get<int>("pciFunction");
      if (pciAddressSupported)
        REQUIRE(getError() == Error::None);
      else
        REQUIRE(getError() == Error::InvalidArgument);

      DeviceRef device = physicalDevice.newDevice();
      REQUIRE(device.getError() == Error::None);
      device.commit();
      REQUIRE(device.getError() == Error::None);
    }
  }

  SECTION("invalid ID")
  {
    PhysicalDeviceRef physicalDevice(-1);
    physicalDevice.get<DeviceType>("type");
    REQUIRE(getError() == Error::InvalidArgument);

    physicalDevice = PhysicalDeviceRef(numDevices);
    physicalDevice.get<DeviceType>("type");
    REQUIRE(getError() == Error::InvalidArgument);
  }
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("device creation", "[device]")
{
  DeviceRef device = makeDevice();

  SECTION("do nothing")
  {
  }

  SECTION("get error")
  {
    REQUIRE(device.getError() == Error::None);
  }

  SECTION("commit")
  {
    device.commit();
    REQUIRE(device.getError() == Error::None);
  }
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("device parameters", "[device_params]")
{
  DeviceRef device = makeAndCommitDevice();

  SECTION("version")
  {
    const int version = device.get<int>("version");
    const int major   = device.get<int>("versionMajor");
    const int minor   = device.get<int>("versionMinor");
    const int patch   = device.get<int>("versionPatch");
    REQUIRE(device.getError() == Error::None);
    REQUIRE(version == OIDN_VERSION);
    REQUIRE(version == major * 10000 + minor * 100 + patch);
  }

  SECTION("type")
  {
    const DeviceType type = device.get<DeviceType>("type");
    REQUIRE(device.getError() == Error::None);
    REQUIRE(type != DeviceType::Default);
  }

  SECTION("capability queries")
  {
    // These must be queryable without error; the actual values are device-dependent
    device.get<bool>("systemMemorySupported");
    device.get<bool>("managedMemorySupported");
    device.get<int>("externalMemoryTypes");
    device.get<int>("externalSemaphoreTypes");
    REQUIRE(device.getError() == Error::None);
  }

  SECTION("verbose round-trip")
  {
    // Setting verbose is ignored if the OIDN_VERBOSE environment variable is set, so skip then
    if (std::getenv("OIDN_VERBOSE") == nullptr)
    {
      // Use a fresh, uncommitted device to avoid emitting any verbose output
      DeviceRef verboseDevice = makeDevice();
      verboseDevice.set("verbose", 0);
      REQUIRE(verboseDevice.getError() == Error::None);
      REQUIRE(verboseDevice.get<int>("verbose") == 0);
    }
  }

  SECTION("invalid parameter name")
  {
    device.get<int>("qwertyuiop");
    REQUIRE(device.getError() == Error::InvalidArgument);
    device.get<int>(nullptr);
    REQUIRE(device.getError() == Error::InvalidArgument);

    // Setting an unknown parameter is an error
    device.set("qwertyuiop", 1);
    REQUIRE(device.getError() == Error::InvalidArgument);
  }
}

// -------------------------------------------------------------------------------------------------

struct ErrorRecord
{
  std::atomic<int> count;
  Error lastError;
  std::string lastMessage;

  ErrorRecord() : count(0), lastError(Error::None) {}
};

void errorCallback(void* userPtr, Error error, const char* message)
{
  ErrorRecord* record = static_cast<ErrorRecord*>(userPtr);
  record->count++;
  record->lastError = error;
  record->lastMessage = message ? message : "";
}

TEST_CASE("error function", "[error_function]")
{
  ErrorRecord record;

  DeviceRef device = makeAndCommitDevice();
  device.setErrorFunction(errorCallback, &record);

  SECTION("error is reported via the callback")
  {
    // Trigger an error by querying an unknown device parameter
    device.get<int>("nonexistentParameter");

    REQUIRE(record.count == 1);
    REQUIRE(record.lastError == Error::InvalidArgument);
    REQUIRE(!record.lastMessage.empty());

    // The same error is still retrievable via getError, including the message
    const char* message = nullptr;
    REQUIRE(device.getError(message) == Error::InvalidArgument);
    REQUIRE(message != nullptr);
  }

  SECTION("callback not invoked on success")
  {
    device.get<int>("nonexistentParameter");
    REQUIRE(record.count == 1);
    device.getError(); // clear the stored error

    // A successful operation must not invoke the error callback
    device.get<int>("version");
    REQUIRE(record.count == 1);
    REQUIRE(device.getError() == Error::None);
  }
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("buffer creation", "[buffer]")
{
  const size_t bufferSize = 1024*768*3*4; // Metal requires shared buffer size to be multiple of 16K
  DeviceRef device = makeAndCommitDevice();

  SECTION("default buffer")
  {
    BufferRef buffer = device.newBuffer(bufferSize);
    REQUIRE(device.getError() == Error::None);
  }

  SECTION("device buffer")
  {
    BufferRef buffer = device.newBuffer(bufferSize, Storage::Device);
    REQUIRE(device.getError() == Error::None);
  }

  SECTION("managed buffer")
  {
    const bool managedMemorySupported = device.get<bool>("managedMemorySupported");
    REQUIRE(device.getError() == Error::None);

    if (managedMemorySupported)
    {
      BufferRef buffer = device.newBuffer(bufferSize, Storage::Managed);
      REQUIRE(device.getError() == Error::None);
    }
  }

  SECTION("shared buffer")
  {
    BufferRef buffer = device.newBuffer(bufferSize);
    REQUIRE(device.getError() == Error::None);

    BufferRef sharedBuffer = device.newBuffer(buffer.getData(), buffer.getSize());
    REQUIRE(device.getError() == Error::None);
  }

  SECTION("zero-sized default buffer")
  {
    BufferRef buffer = device.newBuffer(0);
    REQUIRE(device.getError() == Error::None);
  }

  SECTION("zero-sized device buffer")
  {
    BufferRef buffer = device.newBuffer(0, Storage::Device);
    REQUIRE(device.getError() == Error::None);
  }

  SECTION("zero-sized shared buffer")
  {
    BufferRef buffer = device.newBuffer(bufferSize);
    REQUIRE(device.getError() == Error::None);

    BufferRef sharedBuffer = device.newBuffer(buffer.getData(), 0);
    REQUIRE(device.getError() == Error::None);
  }

#if !defined(OIDN_SANITIZER)
  SECTION("out-of-memory default buffer")
  {
    BufferRef buffer = device.newBuffer(INTPTR_MAX);
    REQUIRE(device.getError() == Error::OutOfMemory);
  }

  SECTION("out-of-memory device buffer")
  {
    BufferRef buffer = device.newBuffer(INTPTR_MAX, Storage::Device);
    REQUIRE(device.getError() == Error::OutOfMemory);
  }
#endif

#if !defined(OIDN_SANITIZER)
  // Passing an invalid enum value is a false positive for UBSan
  SECTION("invalid buffer storage")
  {
    BufferRef buffer = device.newBuffer(bufferSize, static_cast<Storage>(-42));
    REQUIRE(device.getError() == Error::InvalidArgument);
  }
#endif

  SECTION("device released before buffer")
  {
    BufferRef buffer = device.newBuffer(bufferSize);
    REQUIRE(device.getError() == Error::None);
    device.release();
  }
}

TEST_CASE("buffer read/write", "[buffer_rw]")
{
  DeviceRef device = makeAndCommitDevice();

  const int N = 128*1024;
  const size_t bufferSize = N * sizeof(int);
  BufferRef buffer = device.newBuffer(bufferSize, Storage::Device);
  REQUIRE(device.getError() == Error::None);

  std::vector<int> src(N);
  std::vector<int> dst(N);
  for (int i = 0; i < N; ++i)
  {
    src[i] = i+1;
    dst[i] = 0;
  }

  SECTION("sync")
  {
    // Try writing to the buffer from nullptr
    buffer.write(0, bufferSize, nullptr);
    REQUIRE(device.getError() == Error::InvalidArgument);
    // Try writing with buffer overflow
    buffer.write(0, bufferSize+256, src.data());
    REQUIRE(device.getError() == Error::InvalidArgument);
    buffer.write(256, bufferSize, src.data());
    REQUIRE(device.getError() == Error::InvalidArgument);
    buffer.write(std::numeric_limits<size_t>::max(), 1, src.data());
    REQUIRE(device.getError() == Error::InvalidArgument);
    buffer.write(1, std::numeric_limits<size_t>::max(), src.data());
    REQUIRE(device.getError() == Error::InvalidArgument);

    // Write to the buffer
    buffer.write(0, bufferSize, src.data());
    REQUIRE(device.getError() == Error::None);

    // Try reading from the buffer to nullptr
    buffer.read(0, bufferSize, nullptr);
    REQUIRE(device.getError() == Error::InvalidArgument);
    // Try reading with buffer overflow
    buffer.read(0, bufferSize+256, dst.data());
    REQUIRE(device.getError() == Error::InvalidArgument);
    buffer.read(256, bufferSize, dst.data());
    REQUIRE(device.getError() == Error::InvalidArgument);
    buffer.read(std::numeric_limits<size_t>::max(), 1, dst.data());
    REQUIRE(device.getError() == Error::InvalidArgument);
    buffer.read(1, std::numeric_limits<size_t>::max(), dst.data());
    REQUIRE(device.getError() == Error::InvalidArgument);

    // Read from the buffer
    buffer.read(0, bufferSize, dst.data());
    REQUIRE(device.getError() == Error::None);

    // Verify the data
    REQUIRE(memcmp(src.data(), dst.data(), bufferSize) == 0);
  }

  SECTION("async")
  {
    // Try writing to the buffer from nullptr
    buffer.writeAsync(0, bufferSize, nullptr);
    REQUIRE(device.getError() == Error::InvalidArgument);
    // Try writing with buffer overflow
    buffer.writeAsync(0, bufferSize+256, src.data());
    REQUIRE(device.getError() == Error::InvalidArgument);
    buffer.writeAsync(256, bufferSize, src.data());
    REQUIRE(device.getError() == Error::InvalidArgument);
    buffer.writeAsync(std::numeric_limits<size_t>::max(), 1, src.data());
    REQUIRE(device.getError() == Error::InvalidArgument);
    buffer.writeAsync(1, std::numeric_limits<size_t>::max(), src.data());
    REQUIRE(device.getError() == Error::InvalidArgument);

    // Write to the buffer
    buffer.writeAsync(0, bufferSize, src.data());
    REQUIRE(device.getError() == Error::None);

    // Try reading from the buffer to nullptr
    buffer.readAsync(0, bufferSize, nullptr);
    REQUIRE(device.getError() == Error::InvalidArgument);
    // Try reading with buffer overflow
    buffer.readAsync(0, bufferSize+256, dst.data());
    REQUIRE(device.getError() == Error::InvalidArgument);
    buffer.readAsync(256, bufferSize, dst.data());
    REQUIRE(device.getError() == Error::InvalidArgument);
    buffer.readAsync(std::numeric_limits<size_t>::max(), 1, dst.data());
    REQUIRE(device.getError() == Error::InvalidArgument);
    buffer.readAsync(1, std::numeric_limits<size_t>::max(), dst.data());
    REQUIRE(device.getError() == Error::InvalidArgument);

    // Read from the buffer
    buffer.readAsync(0, bufferSize, dst.data());
    REQUIRE(device.getError() == Error::None);

    device.sync();
    REQUIRE(device.getError() == Error::None);

    // Verify the data
    REQUIRE(memcmp(src.data(), dst.data(), bufferSize) == 0);
  }

  SECTION("partial offset")
  {
    // Fill the whole buffer first
    buffer.write(0, bufferSize, src.data());
    REQUIRE(device.getError() == Error::None);

    // Read back a sub-range at a non-zero offset and verify it maps to the right bytes
    const int offset = 64;
    const int count  = 1000;
    std::vector<int> partial(count, 0);
    buffer.read(offset * sizeof(int), count * sizeof(int), partial.data());
    REQUIRE(device.getError() == Error::None);
    REQUIRE(memcmp(partial.data(), src.data() + offset, count * sizeof(int)) == 0);

    // Overwrite a sub-range and verify only that range changed
    std::vector<int> patch(count);
    for (int i = 0; i < count; ++i)
      patch[i] = -(i + 1);
    buffer.write(offset * sizeof(int), count * sizeof(int), patch.data());
    REQUIRE(device.getError() == Error::None);

    buffer.read(0, bufferSize, dst.data());
    REQUIRE(device.getError() == Error::None);
    REQUIRE(memcmp(dst.data() + offset, patch.data(), count * sizeof(int)) == 0);
    // Bytes before the patched range must be untouched
    REQUIRE(memcmp(dst.data(), src.data(), offset * sizeof(int)) == 0);
    // Bytes after the patched range must be untouched
    REQUIRE(memcmp(dst.data() + offset + count, src.data() + offset + count,
                   (N - offset - count) * sizeof(int)) == 0);
  }

  SECTION("zero-size")
  {
    // Fill the whole buffer so that we can verify that empty transfers leave it untouched
    buffer.write(0, bufferSize, src.data());
    REQUIRE(device.getError() == Error::None);

    // Empty transfers are legal at any offset within the buffer, including at its very end
    buffer.write(0, 0, src.data());
    REQUIRE(device.getError() == Error::None);
    buffer.read(0, 0, dst.data());
    REQUIRE(device.getError() == Error::None);
    buffer.write(bufferSize/2, 0, src.data());
    REQUIRE(device.getError() == Error::None);
    buffer.read(bufferSize/2, 0, dst.data());
    REQUIRE(device.getError() == Error::None);
    buffer.write(bufferSize, 0, src.data());
    REQUIRE(device.getError() == Error::None);
    buffer.read(bufferSize, 0, dst.data());
    REQUIRE(device.getError() == Error::None);

    // The host pointer may be null if there is nothing to transfer
    buffer.write(0, 0, nullptr);
    REQUIRE(device.getError() == Error::None);
    buffer.read(bufferSize, 0, nullptr);
    REQUIRE(device.getError() == Error::None);

    // The same must hold for asynchronous transfers
    buffer.writeAsync(0, 0, nullptr);
    REQUIRE(device.getError() == Error::None);
    buffer.readAsync(bufferSize, 0, nullptr);
    REQUIRE(device.getError() == Error::None);
    device.sync();
    REQUIRE(device.getError() == Error::None);

    // An empty transfer past the end of the buffer is still out of bounds
    buffer.write(bufferSize+1, 0, src.data());
    REQUIRE(device.getError() == Error::InvalidArgument);
    buffer.read(bufferSize+1, 0, dst.data());
    REQUIRE(device.getError() == Error::InvalidArgument);

    // None of the empty transfers may have modified the buffer
    for (int i = 0; i < N; ++i)
      dst[i] = 0;
    buffer.read(0, bufferSize, dst.data());
    REQUIRE(device.getError() == Error::None);
    REQUIRE(memcmp(src.data(), dst.data(), bufferSize) == 0);
  }
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("buffer properties", "[buffer_props]")
{
  const size_t bufferSize = 64 * 1024;
  DeviceRef device = makeAndCommitDevice();

  const bool managedMemorySupported = device.get<bool>("managedMemorySupported");
  REQUIRE(device.getError() == Error::None);

  SECTION("default buffer")
  {
    BufferRef buffer = device.newBuffer(bufferSize);
    REQUIRE(device.getError() == Error::None);
    REQUIRE(buffer.getSize() == bufferSize);

    // A default buffer uses managed storage if supported, otherwise host storage, except on D3D12
    // and Vulkan, which support only device storage; it must expose a valid data pointer
    const DeviceType type = device.get<DeviceType>("type");
    const bool deviceOnly = type == DeviceType::D3D12 || type == DeviceType::Vulkan;
    REQUIRE(buffer.getStorage() == (deviceOnly ? Storage::Device :
                                    managedMemorySupported ? Storage::Managed : Storage::Host));
    REQUIRE(buffer.getData() != nullptr);
  }

  SECTION("device buffer")
  {
    BufferRef buffer = device.newBuffer(bufferSize, Storage::Device);
    REQUIRE(device.getError() == Error::None);
    REQUIRE(buffer.getSize() == bufferSize);
    REQUIRE(buffer.getStorage() == Storage::Device);
  }

  SECTION("managed buffer")
  {
    if (managedMemorySupported)
    {
      BufferRef buffer = device.newBuffer(bufferSize, Storage::Managed);
      REQUIRE(device.getError() == Error::None);
      REQUIRE(buffer.getSize() == bufferSize);
      REQUIRE(buffer.getStorage() == Storage::Managed);
    }
  }

  SECTION("empty buffer")
  {
    BufferRef buffer = device.newBuffer(0);
    REQUIRE(device.getError() == Error::None);
    REQUIRE(buffer.getSize() == 0);
  }
}

// -------------------------------------------------------------------------------------------------

#if defined(OIDN_FILTER_RT)

void setFilterImage(FilterRef& filter, const char* name, const std::shared_ptr<ImageBuffer>& image,
                    bool useBuffer = true)
{
  if (useBuffer)
    filter.setImage(name, image->getBuffer(), image->getFormat(), image->getW(), image->getH());
  else
    filter.setImage(name, image->getData(), image->getFormat(), image->getW(), image->getH());
}

std::shared_ptr<ImageBuffer> makeImage(DeviceRef& device, int W, int H, int C = 3,
                                       DataType dataType = DataType::Float32)
{
  return std::make_shared<ImageBuffer>(device, W, H, C, dataType);
}

std::shared_ptr<ImageBuffer> makeConstImage(DeviceRef& device, int W, int H, int C = 3,
                                            DataType dataType = DataType::Float32,
                                            float value = 0.5f)
{
  auto image = std::make_shared<ImageBuffer>(device, W, H, C, dataType);
  for (size_t i = 0; i < image->getSize(); ++i)
    image->set(i, value);
  image->toDevice();
  return image;
}

std::shared_ptr<ImageBuffer> makeRandomImage(DeviceRef& device, int W, int H, int C = 3,
                                             DataType dataType = DataType::Float32,
                                             float minValue = 0.f, float maxValue = 1.f)
{
  Random rng;
  auto image = std::make_shared<ImageBuffer>(device, W, H, C, dataType);
  for (size_t i = 0; i < image->getSize(); ++i)
    image->set(i, minValue + rng.getFloat() * (maxValue - minValue));
  image->toDevice();
  return image;
}

bool isBetween(const std::shared_ptr<ImageBuffer>& image, float a, float b)
{
  image->toHost();
  for (size_t i = 0; i < image->getSize(); ++i)
  {
    const float x = image->get(i);
    if (!std::isfinite(x) || x < a || x > b)
      return false;
  }
  return true;
}

// -------------------------------------------------------------------------------------------------
// A FilterConfig describes a filter's input AOVs (and whether it upscales / is temporal) so the same
// tests can run for every filter without duplication. Filters accept different AOVs, so each config
// lists exactly the ones it needs. Only enabled filter types are listed (a disabled filter's config
// is commented out below), so every newFilter() in the tests is expected to succeed.

struct AOVDesc
{
  const char* name;        // filter image name
  int         channels;    // channel count used by the tests
  float       value;       // constant fill value (denoising a constant image stays ~ that value)
  bool        optional;    // auxiliary AOV that may be left unset (exercised by the "unset image" test)
  int         minChannels; // supported channel-count range: the denoised image accepts 1-4, the
  int         maxChannels; // albedos 1-3, and the geometric AOVs have a fixed layout
};

struct FilterConfig
{
  const char*          type;            // newFilter() type string
  bool                 temporal;        // needs per-frame params (e.g. jitterOffset)
  int                  upscale;         // output resolution = input resolution * upscale
  std::vector<AOVDesc> aovs;            // input AOVs, "color" first
  bool                 hwDepth = false; // the depth is inverted hardware depth (temporal only)
};

std::vector<FilterConfig> getFilterConfigs()
{
  return {
    // Temporal viewport denoiser + upscaler (2x). All AOVs are required, so none can be unset.
    {"RTViewportTemporalDenoiseUpscale", true, 2,
      {{"color",          3, 0.5f, false, 1, 4}, {"diffuseAlbedo", 3, 0.5f, false, 1, 3},
       {"specularAlbedo", 3, 0.5f, false, 1, 3}, {"normal",        3, 0.5f, false, 3, 3},
       {"roughness",      1, 0.5f, false, 1, 1}, {"depth",         1, 1.0f, false, 1, 1},
       {"motion",         3, 0.0f, false, 3, 3}}},
    // The same with reverse-Z hardware depth instead of linear depth
    {"RTViewportTemporalDenoiseUpscale", true, 2,
      {{"color",          3, 0.5f, false, 1, 4}, {"diffuseAlbedo", 3, 0.5f, false, 1, 3},
       {"specularAlbedo", 3, 0.5f, false, 1, 3}, {"normal",        3, 0.5f, false, 3, 3},
       {"roughness",      1, 0.5f, false, 1, 1}, {"depth",         1, 0.1f, false, 1, 1},
       {"motion",         3, 0.0f, false, 3, 3}}, true},
    // Spatial viewport denoiser -- disabled in Device::newFilter; re-enable this config once the
    // filter is re-enabled. Its auxiliary albedo/normal AOVs are optional.
    //{"RTViewportSpatialDenoise", false, 1,
    //  {{"color",  3, 0.5f, false, 1, 4}, {"albedo", 3, 0.5f, true, 1, 3},
    //   {"normal", 3, 0.5f, true,  3, 3}}},
  };
}

// The filter configs and the spatial viewport denoiser with all of its AOVs, for the tests that
// support it
std::vector<FilterConfig> getFilterConfigsWithSpatial()
{
  std::vector<FilterConfig> cfgs = getFilterConfigs();
  cfgs.push_back({"RTViewportSpatialDenoise", false, 1,
                  {{"color",  3, 0.5f, false, 1, 4}, {"albedo", 3, 0.5f, false, 1, 3},
                   {"normal", 3, 0.5f, false, 3, 3}}});
  return cfgs;
}

// Set the temporal per-frame params and the depth params of the config
void setTemporalParams(FilterRef& filter, const FilterConfig& cfg)
{
  filter.set("jitterOffset", 0.0f, 0.0f);
  if (cfg.hwDepth)
  {
    filter.set("cameraNear", 0.1f);
    filter.set("cameraFar", std::numeric_limits<float>::infinity());
    filter.set("hwDepth", true);
    filter.set("invertedDepth", true);
  }
}

// Switch the temporal filter between linear and inverted hardware depth, which rebuilds it
void toggleHwDepth(FilterRef& filter, const FilterConfig& cfg)
{
  filter.set("hwDepth", !cfg.hwDepth);
  if (cfg.hwDepth)
    filter.unset("invertedDepth");
  else
  {
    filter.set("cameraNear", 0.1f);
    filter.set("cameraFar", std::numeric_limits<float>::infinity());
    filter.set("invertedDepth", true);
  }
}

// Bind the config's input AOVs (constant-filled at W x H) to the filter and set the temporal
// per-frame params. Does NOT set the output image -- each test allocates + sets that itself (some
// need control over it), using cfg.upscale for the output resolution. Keep the returned buffers alive
// until after execute().
std::vector<std::shared_ptr<ImageBuffer>> configureFilter(DeviceRef& device, FilterRef& filter,
                                                          const FilterConfig& cfg, int W, int H,
                                                          DataType dataType = DataType::Float16,
                                                          bool useBuffer = true)
{
  std::vector<std::shared_ptr<ImageBuffer>> aovs;
  for (const AOVDesc& aov : cfg.aovs)
  {
    auto image = makeConstImage(device, W, H, aov.channels, dataType, aov.value);
    aovs.push_back(image);
    setFilterImage(filter, aov.name, image, useBuffer);
    REQUIRE(device.getError() == Error::None);
  }
  if (cfg.temporal)
  {
    setTemporalParams(filter, cfg);
    REQUIRE(device.getError() == Error::None);
  }
  return aovs;
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("single filter", "[single_filter][minimal]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));
  const char* filterType = cfg.type;
  const int W = 257;
  const int H = 89;

  // Try creating a filter from a nullptr device
  DeviceRef nullDevice;
  FilterRef nullFilter = nullDevice.newFilter(filterType);
  REQUIRE(!nullFilter);
  REQUIRE(getError() == Error::InvalidArgument);

  // Create the device
  DeviceRef device = makeDevice();

  // Try creating a filter without committing the device
  FilterRef filter = device.newFilter(filterType);
  REQUIRE(!filter);
  REQUIRE(device.getError() == Error::InvalidOperation);

  // Commit the device
  device.commit();
  REQUIRE(device.getError() == Error::None);

  // Try creating an invalid filter type
  filter = device.newFilter("*");
  REQUIRE(!filter);
  REQUIRE(device.getError() == Error::InvalidArgument);
  filter = device.newFilter(nullptr);
  REQUIRE(!filter);
  REQUIRE(device.getError() == Error::InvalidArgument);

  // Create the filter
  filter = device.newFilter(filterType);
  REQUIRE(bool(filter));
  REQUIRE(device.getError() == Error::None);

  // Try executing the filter without committing it
  filter.execute();
  REQUIRE(device.getError() == Error::InvalidOperation);

  // Try committing the filter without setting any images
  filter.commit();
  REQUIRE(device.getError() == Error::InvalidOperation);

  // Create the input and output images (the output is at the upscaled resolution)
  auto input  = makeConstImage(device, W, H, 3, DataType::Float16, 0.5f);
  auto output = makeConstImage(device, W * cfg.upscale, H * cfg.upscale, 3, DataType::Float16, 0.f);

  // Set the output image
  setFilterImage(filter, "output", output);
  REQUIRE(device.getError() == Error::None);

  // Try committing without setting all required images
  filter.commit();
  REQUIRE(device.getError() == Error::InvalidOperation);

  // Try setting an image with nullptr buffer
  auto nullImage = std::make_shared<ImageBuffer>();
  setFilterImage(filter, "color", nullImage);
  REQUIRE(device.getError() == Error::InvalidArgument);

  // Try setting an image with invalid name
  setFilterImage(filter, nullptr, input);
  REQUIRE(device.getError() == Error::InvalidArgument);

#if !defined(OIDN_SANITIZER)
  // Try setting an image with invalid format (passing an invalid enum value is a false positive for
  // UBSan)
  filter.setImage("color", input->getBuffer(), static_cast<Format>(-1), W, H);
  REQUIRE(device.getError() == Error::InvalidArgument);
#endif

  // Try setting an image with buffer overflow
  filter.setImage("color", input->getBuffer(), input->getFormat(), W+1, H);
  REQUIRE(device.getError() == Error::InvalidArgument);
  filter.setImage("color", input->getBuffer(), input->getFormat(), W, H, 1);
  REQUIRE(device.getError() == Error::InvalidArgument);
  filter.setImage("color", input->getBuffer(), input->getFormat(), W, H, 0, 100);
  REQUIRE(device.getError() == Error::InvalidArgument);
  filter.setImage("color", input->getBuffer(), input->getFormat(), W, H, 0, 0, W*100);
  REQUIRE(device.getError() == Error::InvalidArgument);
  filter.setImage("color", input->getBuffer(), input->getFormat(), W, H,
                  std::numeric_limits<size_t>::max());
  REQUIRE(device.getError() == Error::InvalidArgument);
  filter.setImage("color", input->getBuffer(), Format::Float, 2, 2, 0,
                  std::numeric_limits<size_t>::max());
  REQUIRE(device.getError() == Error::InvalidArgument);
  filter.setImage("color", input->getBuffer(), Format::Float, 2, 2, 0, 0,
                  std::numeric_limits<size_t>::max());
  REQUIRE(device.getError() == Error::InvalidArgument);

  // Set the input images
  configureFilter(device, filter, cfg, W, H);

  // Commit the filter
  filter.commit();
  REQUIRE(device.getError() == Error::None);

  SECTION("single filter: 1 frame")
  {
    filter.execute();
    REQUIRE(device.getError() == Error::None);
    REQUIRE(isBetween(output, 0.1f, 1.0f)); // output sanity check
  }

  SECTION("single filter: 3 frames")
  {
    for (int i = 0; i < 3; ++i)
    {
      filter.execute();
      REQUIRE(device.getError() == Error::None);
      REQUIRE(isBetween(output, 0.1f, 1.0f)); // output sanity check
    }
  }

  // Release the device manually to test destroying it when some other object that holds the last
  // reference to it gets destroyed
  device.release();
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("filter parameters", "[filter_params]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigsWithSpatial()));

  DeviceRef device = makeAndCommitDevice();

  FilterRef filter = device.newFilter(cfg.type);
  REQUIRE(bool(filter));

  if (!cfg.temporal)
  {
    SECTION("boolean parameters round-trip")
    {
      filter.set("cleanAux", true);
      REQUIRE(filter.get<bool>("cleanAux") == true);
      filter.set("cleanAux", false);
      REQUIRE(filter.get<bool>("cleanAux") == false);

      REQUIRE(device.getError() == Error::None);
    }
  }

  /*
  SECTION("quality parameter round-trip")
  {
    filter.set("quality", Quality::High);
    REQUIRE(filter.get<Quality>("quality") == Quality::High);
    filter.set("quality", Quality::Balanced);
    REQUIRE(filter.get<Quality>("quality") == Quality::Balanced);
    filter.set("quality", Quality::Fast);
    REQUIRE(filter.get<Quality>("quality") == Quality::Fast);
    REQUIRE(device.getError() == Error::None);

    // Default quality must resolve to a concrete quality mode
    filter.set("quality", Quality::Default);
    REQUIRE(device.getError() == Error::None);
    const Quality resolved = filter.get<Quality>("quality");
    REQUIRE((resolved == Quality::High || resolved == Quality::Balanced ||
             resolved == Quality::Fast));

    // An invalid quality mode must be rejected
    filter.set("quality", static_cast<Quality>(12345));
    REQUIRE(device.getError() == Error::InvalidArgument);
  }
  */

  SECTION("numeric parameters round-trip")
  {
    filter.set("exposure", 2.5f);
    REQUIRE(filter.get<float>("exposure") == 2.5f);
    setFilterImage(filter, "exposure", makeConstImage(device, 1, 1, 1));
    REQUIRE(device.getError() == Error::None);
    filter.get<float>("exposure"); // it is an image now
    REQUIRE(device.getError() == Error::InvalidArgument);
    filter.unset("exposure");
    REQUIRE(std::isnan(filter.get<float>("exposure")));
    REQUIRE(device.getError() == Error::None);

    // maxMemoryMB is not a parameter of the current filters, but will return for tiled filters:
    //filter.set("maxMemoryMB", 1000);
    //REQUIRE(filter.get<int>("maxMemoryMB") == 1000);

    REQUIRE(device.getError() == Error::None);
  }

  if (cfg.temporal)
  {
    SECTION("temporal parameters round-trip")
    {
      for (const char* name : {"cameraNear", "cameraFar"})
      {
        REQUIRE(std::isnan(filter.get<float>(name))); // unset by default
        filter.set(name, 0.2f);
        REQUIRE(filter.get<float>(name) == 0.2f);
        filter.unset(name);
        REQUIRE(std::isnan(filter.get<float>(name)));
      }

      filter.set("jitterOffset", 0.25f, -0.25f);
      float jx = 0.0f, jy = 0.0f;
      filter.get("jitterOffset", jx, jy);
      REQUIRE(jx == 0.25f);
      REQUIRE(jy == -0.25f);

      // Out-of-range and NaN jitter offsets are sanitized to [-0.5, 0.5]
      filter.set("jitterOffset", 1.5f, -std::numeric_limits<float>::infinity());
      filter.get("jitterOffset", jx, jy);
      REQUIRE(jx == 0.5f);
      REQUIRE(jy == -0.5f);
      filter.set("jitterOffset", std::numeric_limits<float>::quiet_NaN(), -0.6f);
      filter.get("jitterOffset", jx, jy);
      REQUIRE(jx == 0.0f);
      REQUIRE(jy == -0.5f);

      filter.set("resetHistory", true);
      REQUIRE(filter.get<bool>("resetHistory") == true);
      filter.set("resetHistory", false);
      REQUIRE(filter.get<bool>("resetHistory") == false);

      REQUIRE(filter.get<bool>("hwDepth") == false);
      filter.set("hwDepth", true);
      REQUIRE(filter.get<bool>("hwDepth") == true);
      REQUIRE(filter.get<bool>("invertedDepth") == false);
      filter.set("invertedDepth", true);
      REQUIRE(filter.get<bool>("invertedDepth") == true);
      filter.set("invertedDepth", false);
      REQUIRE(filter.get<bool>("invertedDepth") == false);
      filter.unset("invertedDepth");
      REQUIRE(filter.get<bool>("invertedDepth") == false);

      REQUIRE(device.getError() == Error::None);
    }
  }

  SECTION("parameters of other filter types")
  {
    // A filter accepts only the images of its own type
    auto image = makeConstImage(device, 8, 8, 3);
    auto checkImages = [&](const std::vector<const char*>& names, bool supported)
    {
      const Error error = supported ? Error::None : Error::InvalidArgument;
      for (const char* name : names)
      {
        setFilterImage(filter, name, image);
        REQUIRE(device.getError() == error);
        filter.unset(name);
        REQUIRE(device.getError() == error);
      }
    };

    checkImages({"albedo"}, !cfg.temporal);
    checkImages({"diffuseAlbedo", "specularAlbedo", "roughness", "depth", "motion", "motionBack"},
                cfg.temporal);

    // The same applies to the other parameters
    if (cfg.temporal)
    {
      filter.set("cleanAux", true);
      REQUIRE(device.getError() == Error::InvalidArgument);
      filter.get<bool>("cleanAux");
      REQUIRE(device.getError() == Error::InvalidArgument);
    }
    else
    {
      for (const char* name : {"resetHistory", "hwDepth", "invertedDepth"})
      {
        filter.set(name, true);
        REQUIRE(device.getError() == Error::InvalidArgument);
      }
      for (const char* name : {"cameraNear", "cameraFar"})
      {
        filter.set(name, 1.f);
        REQUIRE(device.getError() == Error::InvalidArgument);
        filter.unset(name);
        REQUIRE(device.getError() == Error::InvalidArgument);
      }
      for (const char* name : {"jitterOffset", "motionScale"})
      {
        filter.set(name, 0.f, 0.f);
        REQUIRE(device.getError() == Error::InvalidArgument);
      }
    }
  }

  SECTION("invalid parameter name")
  {
    // Getting an unknown parameter is an error
    filter.get<int>("nonexistentParameter");
    REQUIRE(device.getError() == Error::InvalidArgument);

    // Setting an unknown parameter is an error
    filter.set("nonexistentParameter", 1);
    REQUIRE(device.getError() == Error::InvalidArgument);
  }
}

// -------------------------------------------------------------------------------------------------

void multiFilter1PerDeviceTest(DeviceRef& device, const FilterConfig& cfg,
                               const std::vector<int>& sizes, bool reuseFilter)
{
  FilterRef filter;

  for (size_t i = 0; i < sizes.size(); ++i)
  {
    if (i == 0 || !reuseFilter)
    {
      filter = device.newFilter(cfg.type);
      REQUIRE(bool(filter));
    }

    const int in = sizes[i] / cfg.upscale; // sizes are output resolutions
    auto inputs = configureFilter(device, filter, cfg, in, in);
    auto output = makeConstImage(device, in * cfg.upscale, in * cfg.upscale, 3,
                                 DataType::Float16, 0.f);
    setFilterImage(filter, "output", output);
    REQUIRE(device.getError() == Error::None);

    filter.commit();
    REQUIRE(device.getError() == Error::None);

    filter.execute();
    REQUIRE(device.getError() == Error::None);
    REQUIRE(isBetween(output, 0.1f, 1.0f)); // output sanity check
  }
}

void multiFilterNPerDeviceTest(DeviceRef& device, const FilterConfig& cfg,
                               const std::vector<int>& sizes)
{
  std::vector<FilterRef> filters;
  std::vector<std::vector<std::shared_ptr<ImageBuffer>>> inputs;
  std::vector<std::shared_ptr<ImageBuffer>> outputs;

  for (size_t i = 0; i < sizes.size(); ++i)
  {
    filters.push_back(device.newFilter(cfg.type));
    REQUIRE(bool(filters[i]));

    const int in = sizes[i] / cfg.upscale; // sizes are output resolutions
    inputs.push_back(configureFilter(device, filters[i], cfg, in, in));
    outputs.push_back(makeConstImage(device, in * cfg.upscale, in * cfg.upscale, 3,
                                     DataType::Float16, 0.f));
    setFilterImage(filters[i], "output", outputs[i]);
    REQUIRE(device.getError() == Error::None);

    filters[i].commit();
    REQUIRE(device.getError() == Error::None);

    filters[i].execute();
    REQUIRE(device.getError() == Error::None);
    REQUIRE(isBetween(outputs[i], 0.1f, 1.0f)); // output sanity check
  }

  for (size_t i = 0; i < filters.size(); ++i)
  {
    filters[i].execute();
    REQUIRE(device.getError() == Error::None);
    REQUIRE(isBetween(outputs[i], 0.1f, 1.0f)); // output sanity check
  }
}

TEST_CASE("multiple filters", "[multi_filter]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));

  DeviceRef device = makeAndCommitDevice();

  SECTION("1 filter / device: small -> large -> medium (separate filters)")
  {
    multiFilter1PerDeviceTest(device, cfg, {257, 257, 3001, 1024}, false);
  }

  SECTION("1 filter / device: small -> large -> medium (reuse filter)")
  {
    multiFilter1PerDeviceTest(device, cfg, {257, 257, 3001, 1024}, true);
  }

  SECTION("3 filters / device: small")
  {
    multiFilterNPerDeviceTest(device, cfg, {256, 256, 256});
  }

  SECTION("2 filters / device: small -> large")
  {
    multiFilterNPerDeviceTest(device, cfg, {256, 3001});
  }

  SECTION("3 filters / device: large -> small -> medium")
  {
    multiFilterNPerDeviceTest(device, cfg, {3001, 257, 1024});
  }

  SECTION("3 filters / device: small -> medium -> large")
  {
    multiFilterNPerDeviceTest(device, cfg, {400, 1100, 3000});
  }
}

// -------------------------------------------------------------------------------------------------

// Filter with its images
struct FilterInstance
{
  FilterRef filter;
  std::vector<std::shared_ptr<ImageBuffer>> inputs;
  std::shared_ptr<ImageBuffer> output;
};

// Returns a committed filter with a random color image, at input resolution W x H
FilterInstance makeFilterInstance(DeviceRef& device, const FilterConfig& cfg, int W, int H, float maxColor)
{
  FilterInstance instance;
  instance.filter = device.newFilter(cfg.type);
  REQUIRE(bool(instance.filter));
  instance.inputs = configureFilter(device, instance.filter, cfg, W, H);
  instance.inputs[0] = makeRandomImage(device, W, H, 3, DataType::Float32, 0.f, maxColor);
  setFilterImage(instance.filter, "color", instance.inputs[0]);
  instance.output = makeImage(device, W * cfg.upscale, H * cfg.upscale);
  setFilterImage(instance.filter, "output", instance.output);
  instance.filter.commit();
  REQUIRE(device.getError() == Error::None);
  return instance;
}

// The output of a filter must not depend on the other filters of the device, which use the same scratch
// memory, even if they are created and executed between the frames of a sequence
TEST_CASE("independent filters", "[multi_filter]")
{
  const FilterConfig cfg      = GENERATE(from_range(getFilterConfigsWithSpatial()));
  const FilterConfig otherCfg = GENERATE(from_range(getFilterConfigsWithSpatial()));
  const int otherScale = GENERATE(1, 4); // of the resolution of the other filter
  const int IW = 97, IH = 61;            // input resolution

  DeviceRef device = makeAndCommitDevice();

  const int frames = 3;
  FilterInstance ref = makeFilterInstance(device, cfg, IW, IH, 1.f);
  for (int frame = 0; frame < frames; ++frame)
    ref.filter.execute();

  FilterInstance test = makeFilterInstance(device, cfg, IW, IH, 1.f);
  test.filter.execute();
  FilterInstance other = makeFilterInstance(device, otherCfg, IW * otherScale, IH * otherScale, 100.f);
  for (int frame = 1; frame < frames; ++frame)
  {
    other.filter.execute();
    test.filter.execute();
  }
  REQUIRE(device.getError() == Error::None);

  ref.output->toHost();
  test.output->toHost();
  REQUIRE(compareImage(*test.output, *ref.output));
}

// -------------------------------------------------------------------------------------------------

// Resetting the history must restart the sequence exactly, regardless of what the previous frames and the
// other filters of the device have left in the scratch memory
TEST_CASE("history reset", "[history_reset]")
{
  const FilterConfig cfg      = GENERATE(from_range(getFilterConfigs()));
  const FilterConfig otherCfg = GENERATE(from_range(getFilterConfigsWithSpatial()));
  const int IW = 97, IH = 61; // input resolution
  REQUIRE(cfg.temporal);

  DeviceRef device = makeAndCommitDevice();
  FilterInstance test = makeFilterInstance(device, cfg, IW, IH, 1.f);

  // The brightness changes between the frames, so the output depends on the autoexposure history as well
  std::vector<std::shared_ptr<ImageBuffer>> colors;
  for (float maxColor : {1.f, 8.f, 0.25f})
    colors.push_back(makeRandomImage(device, IW, IH, 3, DataType::Float32, 0.f, maxColor));

  // Returns the outputs of the next frames
  auto run = [&]()
  {
    std::vector<std::shared_ptr<ImageBuffer>> outputs;
    for (const auto& color : colors)
    {
      setFilterImage(test.filter, "color", color);
      outputs.push_back(makeImage(device, IW * cfg.upscale, IH * cfg.upscale));
      setFilterImage(test.filter, "output", outputs.back());
      test.filter.commit();
      test.filter.execute();
      REQUIRE(device.getError() == Error::None);
      outputs.back()->toHost();
    }
    return outputs;
  };

  auto first = run();

  // Without a reset, the history must have an effect
  auto next = run();
  REQUIRE(!compareImage(*next[0], *first[0]));

  // Fill the scratch memory with the data of a larger filter
  FilterInstance other = makeFilterInstance(device, otherCfg, IW * 4, IH * 4, 100.f);
  other.filter.execute();
  REQUIRE(device.getError() == Error::None);

  test.filter.set("resetHistory", true);
  auto reset = run();
  for (size_t i = 0; i < first.size(); ++i)
    REQUIRE(compareImage(*reset[i], *first[i]));
}

// -------------------------------------------------------------------------------------------------

// Exposure of a frame, which is passed as a value or as an image, and is automatic if unset
struct Exposure
{
  std::optional<float> value;
  std::optional<DataType> dataType = std::nullopt; // of the image, unset if passed as a value
  bool useBuffer = true;                           // otherwise the image is passed as a pointer
};

TEST_CASE("exposure", "[exposure]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigsWithSpatial()));
  constexpr int binSize = 16;                   // of the autoexposure
  const int IW = 7 * binSize, IH = 5 * binSize; // input resolution

  DeviceRef device = makeAndCommitDevice();

  // Gray image that repeats in the bins, whose average luminances are thus all the same
  auto color = makeImage(device, IW, IH);
  auto bin   = makeRandomImage(device, binSize, binSize, 1);
  float sum = 0.f;
  for (size_t i = 0; i < bin->getSize(); ++i)
    sum += bin->get(i);
  for (size_t h = 0; h < color->getH(); ++h)
    for (size_t w = 0; w < color->getW(); ++w)
      for (size_t c = 0; c < color->getC(); ++c)
        color->set(h, w, c, bin->get(h % binSize, w % binSize, 0));
  color->toDevice();
  const float autoexposure = 0.18f * float(bin->getSize()) / sum;

  // Returns the output of the last frame of a sequence with the specified exposures
  auto run = [&](const std::vector<Exposure>& exposures)
  {
    std::vector<std::shared_ptr<ImageBuffer>> exposureImages;
    FilterRef filter = device.newFilter(cfg.type);
    REQUIRE(bool(filter));
    auto inputs = configureFilter(device, filter, cfg, IW, IH);
    setFilterImage(filter, "color", color);
    auto output = makeImage(device, IW * cfg.upscale, IH * cfg.upscale);
    setFilterImage(filter, "output", output);
    for (const auto& exposure : exposures)
    {
      if (exposure.dataType)
      {
        exposureImages.push_back(makeConstImage(device, 1, 1, 1, *exposure.dataType, *exposure.value));
        setFilterImage(filter, "exposure", exposureImages.back(), exposure.useBuffer);
      }
      else if (exposure.value)
        filter.set("exposure", *exposure.value);
      else
        filter.unset("exposure");
      filter.commit();
      filter.execute();
      REQUIRE(device.getError() == Error::None);
    }
    output->toHost();
    return output;
  };

  SECTION("autoexposure after an exposure")
  {
    // The autoexposure must not be smoothed with a value that it has not computed for the previous frame
    const float exposure = 0.1f * autoexposure;
    auto ref = run({{exposure}, {autoexposure}, {autoexposure}, {autoexposure}});
    for (const Exposure& first : {Exposure{exposure}, Exposure{exposure, DataType::Float32}})
    {
      auto test = run({first, {}, {}, {}});
      REQUIRE(std::get<0>(compareImage(*test, *ref, 0.001)) == 0);
    }
  }

  SECTION("exposure image")
  {
    // Passing the exposure differently must change neither the output nor the history. The values are
    // representable in half precision.
    auto ref = run({{0.25f}, {4.f}, {}, {0.75f}, {0.5f}});

    // Image pointers are not supported on Metal, D3D12 and Vulkan
    const DeviceType type = device.get<DeviceType>("type");
    const bool pointerSupported =
      type != DeviceType::Metal && type != DeviceType::D3D12 && type != DeviceType::Vulkan;

    for (DataType dataType : {DataType::Float32, DataType::Float16})
    {
      for (bool useBuffer : {true, false})
      {
        if (!useBuffer && !pointerSupported)
          continue;

        auto test = run({{0.25f, dataType, useBuffer}, {4.f, dataType, useBuffer}, {}, {0.75f},
                         {0.5f, dataType, useBuffer}});
        REQUIRE(compareImage(*test, *ref));
      }
    }
    REQUIRE(!compareImage(*run({{4.f}}), *run({{0.25f}}))); // the exposure has an effect
  }

  SECTION("invalid exposure image")
  {
    // An invalid exposure degrades the output but keeps it finite
    for (float value : {0.f, -1.f, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()})
      REQUIRE(isBetween(run({{value, DataType::Float32}, {value, DataType::Float32}, {}}), 0.f, 1.f));

    const int invalidDims[][3] = {{2, 1, 1}, {1, 2, 1}, {1, 1, 3}}; // W, H, C
    for (const auto& dims : invalidDims)
    {
      FilterRef filter = device.newFilter(cfg.type);
      auto inputs = configureFilter(device, filter, cfg, IW, IH);
      setFilterImage(filter, "output", makeImage(device, IW * cfg.upscale, IH * cfg.upscale));
      setFilterImage(filter, "exposure", makeConstImage(device, dims[0], dims[1], dims[2]));
      REQUIRE(device.getError() == Error::None);
      filter.commit();
      REQUIRE(device.getError() == Error::InvalidOperation);
    }
  }
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("single device", "[single_device][minimal]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));
  const std::vector<int> sizes = {111, 256, 80}; // output resolutions

  for (size_t i = 0; i < sizes.size(); ++i)
  {
    DeviceRef device = makeAndCommitDevice();

    FilterRef filter = device.newFilter(cfg.type);
    REQUIRE(bool(filter));

    const int in = sizes[i] / cfg.upscale;
    auto inputs = configureFilter(device, filter, cfg, in, in);
    auto output = makeConstImage(device, in * cfg.upscale, in * cfg.upscale, 3, DataType::Float16, 0.f);
    setFilterImage(filter, "output", output);
    REQUIRE(device.getError() == Error::None);

    filter.commit();
    REQUIRE(device.getError() == Error::None);

    filter.execute();
    REQUIRE(device.getError() == Error::None);
    REQUIRE(isBetween(output, 0.1f, 1.0f)); // output sanity check
  }
}

TEST_CASE("multiple devices", "[multi_device][minimal]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));
  const std::vector<int> sizes = {111, 256, 80}; // output resolutions

  std::vector<DeviceRef> devices;
  std::vector<FilterRef> filters;
  std::vector<std::vector<std::shared_ptr<ImageBuffer>>> inputs;
  std::vector<std::shared_ptr<ImageBuffer>> outputs;

  for (size_t i = 0; i < sizes.size(); ++i)
  {
    devices.push_back(makeAndCommitDevice());

    FilterRef filter = devices[i].newFilter(cfg.type);
    REQUIRE(bool(filter));
    filters.push_back(filter);

    const int in = sizes[i] / cfg.upscale;
    inputs.push_back(configureFilter(devices[i], filters[i], cfg, in, in));
    outputs.push_back(makeConstImage(devices[i], in * cfg.upscale, in * cfg.upscale, 3,
                                     DataType::Float16, 0.f));
    setFilterImage(filters[i], "output", outputs[i]);
    REQUIRE(devices[i].getError() == Error::None);

    filters[i].commit();
    REQUIRE(devices[i].getError() == Error::None);
  }

  SECTION("lazy release")
  {
    for (size_t i = 0; i < devices.size(); ++i)
    {
      filters[i].execute();
      REQUIRE(devices[i].getError() == Error::None);
      REQUIRE(isBetween(outputs[i], 0.1f, 1.0f)); // output sanity check
    }
  }

  SECTION("eager release")
  {
    for (size_t i = 0; i < devices.size(); ++i)
    {
      filters[i].execute();
      REQUIRE(devices[i].getError() == Error::None);
      REQUIRE(isBetween(outputs[i], 0.1f, 1.0f)); // output sanity check

      inputs[i].clear();
      outputs[i].reset();
      filters[i].release();
      devices[i].release();
    }
  }
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("shared image", "[shared_image]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));
  const int W = 198; // output resolution
  const int H = 300;
  const int IW = W / cfg.upscale;
  const int IH = H / cfg.upscale;
  const int outW = IW * cfg.upscale;
  const int outH = IH * cfg.upscale;

  DeviceRef device = makeAndCommitDevice();

  SECTION("buffer allocator")
  {
    // Not supported on Metal, D3D12 and Vulkan
    const DeviceType type = device.get<DeviceType>("type");
    if (type != DeviceType::Metal && type != DeviceType::D3D12 && type != DeviceType::Vulkan)
    {
      FilterRef filter = device.newFilter(cfg.type);
      REQUIRE(bool(filter));

      // Bind every AOV via the device buffer's host-accessible data pointer (useBuffer=false)
      auto inputs = configureFilter(device, filter, cfg, IW, IH, DataType::Float16, false);
      auto output = makeImage(device, outW, outH, 3, DataType::Float16);
      setFilterImage(filter, "output", output, false);
      REQUIRE(device.getError() == Error::None);

      filter.commit();
      REQUIRE(device.getError() == Error::None);

      filter.execute();
      REQUIRE(device.getError() == Error::None);
    }
  }

  SECTION("system allocator")
  {
    FilterRef filter = device.newFilter(cfg.type);
    REQUIRE(bool(filter));

    const bool systemMemorySupported = device.get<bool>("systemMemorySupported");
    REQUIRE(device.getError() == Error::None);

    // Bind every AOV + output from plain system (host) memory.
    std::vector<std::vector<int16_t>> aovMem;
    for (const AOVDesc& aov : cfg.aovs)
      aovMem.emplace_back(size_t(IW) * IH * aov.channels, 0);
    std::vector<int16_t> output(size_t(outW) * outH * 3);

    static const Format halfFormats[] = {Format::Undefined, Format::Half, Format::Half2, Format::Half3, Format::Half4};
    for (size_t a = 0; a < cfg.aovs.size(); ++a)
      filter.setImage(cfg.aovs[a].name, aovMem[a].data(), halfFormats[cfg.aovs[a].channels], IW, IH);
    filter.setImage("output", output.data(), Format::Half3, outW, outH);

    if (cfg.temporal)
      setTemporalParams(filter, cfg);

    if (systemMemorySupported)
    {
      REQUIRE(device.getError() == Error::None);
      filter.commit();
      REQUIRE(device.getError() == Error::None);
      filter.execute();
      REQUIRE(device.getError() == Error::None);
    }
    else
    {
      REQUIRE(device.getError() == Error::InvalidArgument);
    }
  }
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("inplace filter", "[inplace_filter]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));

  // In-place filtering requires the input and output to share a buffer, so it is only meaningful
  // when the filter does not upscale (input resolution == output resolution).
  if (cfg.upscale != 1)
    return;

  // Metal requires shared buffer size to be multiple of 16K
  const int W = 1920;
  const int H = 1080;

  DeviceRef device = makeAndCommitDevice();

  FilterRef filter = device.newFilter(cfg.type);
  REQUIRE(bool(filter));

  // Bind the required AOVs, then rebind color to a random image for a stronger in-place test.
  auto inputs = configureFilter(device, filter, cfg, W, H);
  auto refColor  = makeRandomImage(device, W, H);
  auto refOutput = makeImage(device, W, H);
  setFilterImage(filter, "color",  refColor);
  setFilterImage(filter, "output", refOutput);

  //filter.set("maxMemoryMB", 0); // not a parameter of the current filters; forces multiple tiles when reintroduced

  filter.commit();
  REQUIRE(device.getError() == Error::None);

  filter.execute();
  REQUIRE(device.getError() == Error::None);

  SECTION("same buffer")
  {
    auto color = refColor->clone();
    setFilterImage(filter, "color", color);
    setFilterImage(filter, "output", color);

    filter.commit();
    REQUIRE(device.getError() == Error::None);

    filter.execute();
    REQUIRE(device.getError() == Error::None);

    REQUIRE(compareImage(*color, *refOutput));
  }

  SECTION("aliased shared buffers")
  {
    auto color = refColor->clone();
    BufferRef colorBuffer  = color->getBuffer();
    BufferRef outputBuffer = device.newBuffer(colorBuffer.getData(), colorBuffer.getSize());

    filter.setImage("color",  colorBuffer,  color->getFormat(), W, H);
    filter.setImage("output", outputBuffer, color->getFormat(), W, H);

    filter.commit();
    REQUIRE(device.getError() == Error::None);

    filter.execute();
    REQUIRE(device.getError() == Error::None);

    REQUIRE(compareImage(*color, *refOutput));
  }
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("filter update", "[filter_update]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));
  const int W = 211; // output resolution
  const int H = 599;
  const int IW = W / cfg.upscale;
  const int IH = H / cfg.upscale;

  DeviceRef device = makeAndCommitDevice();

  FilterRef filter = device.newFilter(cfg.type);
  REQUIRE(bool(filter));

  //filter.set("quality", Quality::High);

  auto inputs = configureFilter(device, filter, cfg, IW, IH);
  auto output = makeConstImage(device, IW * cfg.upscale, IH * cfg.upscale, 3,
                               DataType::Float16, 0.f);
  setFilterImage(filter, "output", output);

  filter.commit();
  REQUIRE(device.getError() == Error::None);

  filter.execute();
  REQUIRE(device.getError() == Error::None);

  // First optional AOV (if any); only optional AOVs may be unset.
  const char* optionalAOV = nullptr;
  for (const AOVDesc& aov : cfg.aovs)
    if (aov.optional) { optionalAOV = aov.name; break; }

  SECTION("no updates")
  {
    // No changes
  }

  SECTION("same image size")
  {
    inputs = configureFilter(device, filter, cfg, IW, IH);
  }

  SECTION("larger image size")
  {
    inputs = configureFilter(device, filter, cfg, IW*2, IH*2);
    output = makeConstImage(device, IW*2 * cfg.upscale, IH*2 * cfg.upscale, 3,
                            DataType::Float16, 0.f);
    setFilterImage(filter, "output", output);
  }

  SECTION("smaller image size")
  {
    inputs = configureFilter(device, filter, cfg, IW/2, IH/2);
    output = makeConstImage(device, (IW/2) * cfg.upscale, (IH/2) * cfg.upscale, 3,
                            DataType::Float16, 0.f);
    setFilterImage(filter, "output", output);
  }

  SECTION("different image format")
  {
    inputs[0] = makeConstImage(device, IW, IH, 3, DataType::Float32, 0.5f);
    setFilterImage(filter, "color", inputs[0]);
  }

  if (optionalAOV)
  {
    SECTION("unset image")
    {
      filter.unset(optionalAOV);
    }

    SECTION("unset image by setting to nullptr")
    {
      filter.setImage(optionalAOV, nullptr, Format::Float3, 0, 0);
    }
  }

  if (cfg.temporal)
  {
    SECTION("different mode")
    {
      toggleHwDepth(filter, cfg);
    }
  }

  /*
  SECTION("different quality")
  {
    filter.set("quality", Quality::Balanced);
  }
  */

  filter.commit();
  REQUIRE(device.getError() == Error::None);

  filter.execute();
  REQUIRE(device.getError() == Error::None);
  REQUIRE(isBetween(output, 0.1f, 1.0f)); // output sanity check
}

// -------------------------------------------------------------------------------------------------

// Setting an output image of the same size and format does not rebuild the filter, but the next
// execution must still write it
TEST_CASE("output image update", "[output_update]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigsWithSpatial()));
  const int IW = 97; // input resolution
  const int IH = 61;
  const float unwritten = -1.f; // filters do not output negative values

  DeviceRef device = makeAndCommitDevice();

  FilterRef filter = device.newFilter(cfg.type);
  REQUIRE(bool(filter));

  auto inputs = configureFilter(device, filter, cfg, IW, IH);
  std::shared_ptr<ImageBuffer> outputs[2];
  for (auto& output : outputs)
  {
    output = makeConstImage(device, IW * cfg.upscale, IH * cfg.upscale, 3, DataType::Float16, unwritten);
    setFilterImage(filter, "output", output);
    filter.commit();
    REQUIRE(device.getError() == Error::None);

    filter.execute();
    REQUIRE(device.getError() == Error::None);
    REQUIRE(isBetween(output, 0.1f, 1.0f));
  }
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("missing input image", "[missing_input]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));
  const int W = 192; // output resolution
  const int H = 128;
  const int inW = W / cfg.upscale;
  const int inH = H / cfg.upscale;

  DeviceRef device = makeAndCommitDevice();

  // Leave out one AOV at a time. A missing *required* image must be rejected at commit (rather than
  // slipping through to execute or surfacing as an opaque internal error), and the message must name
  // the image so the caller can act on it. A missing *optional* image must still work.
  for (size_t skip = 0; skip < cfg.aovs.size(); ++skip)
  {
    DYNAMIC_SECTION("without " << cfg.aovs[skip].name)
    {
      FilterRef filter = device.newFilter(cfg.type);
      REQUIRE(bool(filter));

      std::vector<std::shared_ptr<ImageBuffer>> inputs;
      for (size_t i = 0; i < cfg.aovs.size(); ++i)
      {
        if (i == skip)
          continue;
        const AOVDesc& aov = cfg.aovs[i];
        auto image = makeConstImage(device, inW, inH, aov.channels, DataType::Float16, aov.value);
        inputs.push_back(image);
        setFilterImage(filter, aov.name, image);
      }

      auto output = makeConstImage(device, inW * cfg.upscale, inH * cfg.upscale, 3,
                                   DataType::Float16, 0.f);
      setFilterImage(filter, "output", output);

      if (cfg.temporal)
        setTemporalParams(filter, cfg);
      REQUIRE(device.getError() == Error::None);

      filter.commit();

      if (cfg.aovs[skip].optional)
      {
        // Optional auxiliary images may be left unset
        REQUIRE(device.getError() == Error::None);
        filter.execute();
        REQUIRE(device.getError() == Error::None);
      }
      else
      {
        // An incomplete set of required images is an unsupported combination of input features,
        // reported like any other one -- at commit, not later at execute
        const char* message = nullptr;
        REQUIRE(device.getError(message) == Error::InvalidOperation);
        REQUIRE(message != nullptr);
        REQUIRE(std::string(message).find("unsupported combination of input features")
                != std::string::npos);
      }
    }
  }

  // User weights replace the model's data, not the input layout the graph is built for, so the same
  // requirements apply: an incomplete set must still be rejected, and rejected for the *input*,
  // before the weights blob is even parsed.
  SECTION("missing required image with user weights")
  {
    size_t required = cfg.aovs.size();
    for (size_t i = 0; i < cfg.aovs.size(); ++i)
      if (!cfg.aovs[i].optional) { required = i; break; }

    if (required < cfg.aovs.size())
    {
      FilterRef filter = device.newFilter(cfg.type);
      REQUIRE(bool(filter));

      std::vector<std::shared_ptr<ImageBuffer>> inputs;
      for (size_t i = 0; i < cfg.aovs.size(); ++i)
      {
        if (i == required)
          continue;
        const AOVDesc& aov = cfg.aovs[i];
        auto image = makeConstImage(device, inW, inH, aov.channels, DataType::Float16, aov.value);
        inputs.push_back(image);
        setFilterImage(filter, aov.name, image);
      }

      auto output = makeConstImage(device, inW * cfg.upscale, inH * cfg.upscale, 3,
                                   DataType::Float16, 0.f);
      setFilterImage(filter, "output", output);

      if (cfg.temporal)
        setTemporalParams(filter, cfg);

      std::vector<uint8_t> weights(900, 0xAB); // not a valid blob; the input must be rejected first
      filter.setData("weights", weights.data(), weights.size());
      REQUIRE(device.getError() == Error::None);

      filter.commit();

      const char* message = nullptr;
      REQUIRE(device.getError(message) == Error::InvalidOperation);
      REQUIRE(message != nullptr);
      REQUIRE(std::string(message).find("unsupported combination of input features")
              != std::string::npos);
    }
  }
}

// -------------------------------------------------------------------------------------------------

// The depth image may contain inverted (reverse-Z) or non-inverted hardware depth instead of linear
// depth, and the same surfaces must give the same output in all representations
TEST_CASE("hardware depth", "[hw_depth]")
{
  const char* filterType = "RTViewportTemporalDenoiseUpscale";
  const int W = 96; // input resolution
  const int H = 64;
  const float nearZ = 0.5f; // with an infinite far plane, hardware depth = nearZ / linear depth

  DeviceRef device = makeAndCommitDevice();

  // The AOVs other than the depth, shared by the filters
  std::vector<std::pair<const char*, std::shared_ptr<ImageBuffer>>> inputs = {
    {"color",          makeRandomImage(device, W, H, 3, DataType::Float16, 0.f, 4.f)},
    {"diffuseAlbedo",  makeRandomImage(device, W, H, 3, DataType::Float16)},
    {"specularAlbedo", makeRandomImage(device, W, H, 3, DataType::Float16)},
    {"normal",         makeRandomImage(device, W, H, 3, DataType::Float16, -1.f, 1.f)},
    {"roughness",      makeRandomImage(device, W, H, 1, DataType::Float16)},
    {"motion",         makeConstImage(device, W, H, 3, DataType::Float16, 0.f)},
  };

  // Linear depths that are powers of two, so the conversions between the representations are exact
  auto linearDepth      = makeImage(device, W, H, 1);
  auto invertedDepth    = makeImage(device, W, H, 1);
  auto nonInvertedDepth = makeImage(device, W, H, 1);
  Random rng;
  for (size_t i = 0; i < linearDepth->getSize(); ++i)
  {
    const float value = std::ldexp(1.f, int(rng.getFloat() * 8.f));
    linearDepth->set(i, value);
    invertedDepth->set(i, nearZ / value);
    nonInvertedDepth->set(i, 1.f - nearZ / value);
  }
  linearDepth->toDevice();
  invertedDepth->toDevice();
  nonInvertedDepth->toDevice();

  // Hardware depth if inverted is set
  auto newFilter = [&](const std::shared_ptr<ImageBuffer>& depth, std::optional<bool> inverted,
                       const std::shared_ptr<ImageBuffer>& output)
  {
    FilterRef filter = device.newFilter(filterType);
    REQUIRE(bool(filter));
    for (const auto& input : inputs)
      setFilterImage(filter, input.first, input.second);
    setFilterImage(filter, "depth", depth);
    setFilterImage(filter, "output", output);
    if (inverted)
    {
      filter.set("hwDepth", true);
      filter.set("invertedDepth", *inverted);
      filter.set("cameraNear", nearZ);
      filter.set("cameraFar", std::numeric_limits<float>::infinity());
    }
    REQUIRE(device.getError() == Error::None);
    return filter;
  };

  SECTION("same output as linear depth")
  {
    auto output            = makeConstImage(device, W * 2, H * 2, 3, DataType::Float16, 0.f);
    auto invertedOutput    = makeConstImage(device, W * 2, H * 2, 3, DataType::Float16, 0.f);
    auto nonInvertedOutput = makeConstImage(device, W * 2, H * 2, 3, DataType::Float16, 0.f);
    FilterRef filter            = newFilter(linearDepth, std::nullopt, output);
    FilterRef invertedFilter    = newFilter(invertedDepth, true, invertedOutput);
    FilterRef nonInvertedFilter = newFilter(nonInvertedDepth, false, nonInvertedOutput);

    // The history carries the depth over frames, so run a few with a different jitter each
    for (int frame = 0; frame < 3; ++frame)
    {
      for (FilterRef* f : {&filter, &invertedFilter, &nonInvertedFilter})
      {
        f->set("jitterOffset", 0.25f * frame, -0.125f * frame);
        f->commit();
        f->execute();
        REQUIRE(device.getError() == Error::None);
      }

      output->toHost();
      for (const auto& hwOutput : {invertedOutput, nonInvertedOutput})
      {
        hwOutput->toHost();
        REQUIRE(memcmp(output->getHostData(), hwOutput->getHostData(), output->getByteSize()) == 0);
      }
    }
  }

  SECTION("depth parameters")
  {
    // invertedDepth, cameraNear and cameraFar must be set with hardware depth, and invertedDepth must
    // not be enabled with linear depth
    auto output = makeConstImage(device, W * 2, H * 2, 3, DataType::Float16, 0.f);
    FilterRef filter = newFilter(linearDepth, std::nullopt, output);
    const char* message = nullptr;

    auto checkMissing = [&](const std::string& name)
    {
      filter.commit();
      REQUIRE(device.getError(message) == Error::InvalidOperation);
      REQUIRE(message != nullptr);
      REQUIRE(std::string(message).find("'" + name + "' must be set") != std::string::npos);
    };

    // Hardware depth is set in the depth image
    for (const char* name : {"hwDepth", "linearDepth"})
    {
      setFilterImage(filter, name, invertedDepth);
      REQUIRE(device.getError() == Error::InvalidArgument);
    }

    filter.set("hwDepth", true);
    checkMissing("invertedDepth");
    filter.set("invertedDepth", true);
    checkMissing("cameraNear");
    filter.set("cameraNear", nearZ);
    checkMissing("cameraFar");
    filter.set("cameraFar", std::numeric_limits<float>::infinity());

    // The direction may change between frames
    for (bool inverted : {true, false})
    {
      setFilterImage(filter, "depth", inverted ? invertedDepth : nonInvertedDepth);
      filter.set("invertedDepth", inverted);
      filter.commit();
      REQUIRE(device.getError() == Error::None);
      filter.execute();
      REQUIRE(device.getError() == Error::None);
    }

    // The clip planes may be unset too, which does not rebuild the filter but must be still detected
    filter.unset("cameraFar");
    checkMissing("cameraFar");
    filter.unset("cameraNear");
    checkMissing("cameraNear");

    // Linear depth does not require them
    setFilterImage(filter, "depth", linearDepth);
    filter.set("hwDepth", false);
    filter.set("invertedDepth", true);
    filter.commit();
    REQUIRE(device.getError(message) == Error::InvalidOperation);
    REQUIRE(message != nullptr);
    REQUIRE(std::string(message).find("'invertedDepth' cannot be enabled") != std::string::npos);

    filter.set("invertedDepth", false);
    filter.commit();
    REQUIRE(device.getError() == Error::None);
    filter.unset("invertedDepth");
    filter.commit();
    REQUIRE(device.getError() == Error::None);
    filter.execute();
    REQUIRE(device.getError() == Error::None);

    filter.set("hwDepth", true);
    filter.commit();
    REQUIRE(device.getError() == Error::InvalidOperation);
  }

  SECTION("linear depth ignores near/far and treats non-positive/NaN/inf as sky")
  {
    auto refDepth = makeImage(device, W, H, 1);
    auto altDepth = makeImage(device, W, H, 1);
    for (size_t i = 0; i < refDepth->getSize(); ++i)
    {
      const float base = 1.f + float(i % 16);
      if (i % 5 == 0)
      {
        refDepth->set(i, std::numeric_limits<float>::max());
        const size_t kind = (i / 5) % 4;
        altDepth->set(i, kind == 0 ? 0.f :
                         kind == 1 ? -1.f :
                         kind == 2 ? std::numeric_limits<float>::infinity() :
                                     std::numeric_limits<float>::quiet_NaN());
      }
      else
      {
        refDepth->set(i, base);
        altDepth->set(i, base);
      }
    }
    refDepth->toDevice();
    altDepth->toDevice();

    auto outRef = makeConstImage(device, W * 2, H * 2, 3, DataType::Float16, 0.f);
    auto outAlt = makeConstImage(device, W * 2, H * 2, 3, DataType::Float16, 0.f);
    FilterRef fRef = newFilter(refDepth, std::nullopt, outRef);
    FilterRef fAlt = newFilter(altDepth, std::nullopt, outAlt);
    // Different cameraNear/cameraFar values must have no effect on linear depth
    fAlt.set("cameraNear", 5.0f);
    fAlt.set("cameraFar", 20.0f);

    for (int frame = 0; frame < 3; ++frame)
    {
      for (FilterRef* f : {&fRef, &fAlt})
      {
        f->set("jitterOffset", 0.25f * frame, -0.125f * frame);
        f->commit();
        f->execute();
        REQUIRE(device.getError() == Error::None);
      }
      outRef->toHost();
      outAlt->toHost();
      REQUIRE(memcmp(outRef->getHostData(), outAlt->getHostData(), outRef->getByteSize()) == 0);
    }
  }
}

// -------------------------------------------------------------------------------------------------

// Every channel count the denoised image supports must work end to end, not just be accepted at
// commit. Color and output must have the same count, so both are bound at it.
TEST_CASE("denoised image channels", "[image_channels]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));
  const int W = 192, H = 128;
  const int inW = W / cfg.upscale, inH = H / cfg.upscale;

  DeviceRef device = makeAndCommitDevice();
  const AOVDesc& color = cfg.aovs[0];
  REQUIRE(std::string(color.name) == "color");

  for (int c = color.minChannels; c <= color.maxChannels; ++c)
  {
    DYNAMIC_SECTION("denoising a " << c << "-channel image")
    {
      FilterRef filter = device.newFilter(cfg.type);
      REQUIRE(bool(filter));

      std::vector<std::shared_ptr<ImageBuffer>> inputs;
      for (size_t i = 0; i < cfg.aovs.size(); ++i)
      {
        const AOVDesc& aov = cfg.aovs[i];
        auto image = makeConstImage(device, inW, inH, (i == 0) ? c : aov.channels,
                                    DataType::Float16, aov.value);
        inputs.push_back(image);
        setFilterImage(filter, aov.name, image);
      }

      auto output = makeConstImage(device, inW * cfg.upscale, inH * cfg.upscale, c,
                                   DataType::Float16, 0.f);
      setFilterImage(filter, "output", output);

      if (cfg.temporal)
        setTemporalParams(filter, cfg);

      filter.commit();
      REQUIRE(device.getError() == Error::None);
      filter.execute();
      REQUIRE(device.getError() == Error::None);

      REQUIRE(output->getC() == c);

      // Aggregated into one assertion; a REQUIRE per pixel would add ~250k to the suite.
      output->toHost();
      bool allFinite = true;
      for (size_t i = 0; i < output->getSize() && allFinite; ++i)
        allFinite = std::isfinite(float(output->get(i)));
      REQUIRE(allFinite);
    }
  }
}

// -------------------------------------------------------------------------------------------------

// Every channel of the output, including the alpha of a 4-channel image, is a convex combination of
// input values, thus it must stay in the range of the input (e.g. [0, 1] for LDR colors and alpha), and
// a constant image must stay exactly constant. This must hold for an FP32 output too, whose format does
// not hide the rounding errors of the filter. There is no motion, as the history is zero outside the
// image.
TEST_CASE("output range", "[output_range]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigsWithSpatial()));
  const DataType outputDataType = GENERATE(DataType::Float32, DataType::Float16);
  const int C = GENERATE(3, 4); // channels of the color and the output
  const int IW = 97, IH = 61;   // input resolution
  const float ranges[][2] = {{0.f, 0.f}, {0.75f, 0.75f}, {1.f, 1.f}, {0.f, 1.f}}; // color, exact in FP16

  DeviceRef device = makeAndCommitDevice();

  for (const auto& range : ranges)
  {
    FilterRef filter = device.newFilter(cfg.type);
    REQUIRE(bool(filter));
    auto inputs = configureFilter(device, filter, cfg, IW, IH);
    auto color = makeRandomImage(device, IW, IH, C, DataType::Float32, range[0], range[1]);
    setFilterImage(filter, "color", color);
    auto output = makeImage(device, IW * cfg.upscale, IH * cfg.upscale, C, outputDataType);
    setFilterImage(filter, "output", output);
    filter.commit();
    REQUIRE(device.getError() == Error::None);

    // The temporal filter accumulates its history from the second frame
    for (int frame = 0; frame < 3; ++frame)
    {
      filter.execute();
      REQUIRE(device.getError() == Error::None);
      INFO("range [" << range[0] << ", " << range[1] << "], frame " << frame);
      REQUIRE(isBetween(output, range[0], range[1]));
    }
  }
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("input image channels", "[input_channels]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));
  const int W = 192; // output resolution
  const int H = 128;
  const int inW = W / cfg.upscale;
  const int inH = H / cfg.upscale;

  DeviceRef device = makeAndCommitDevice();

  // Binding an AOV with a channel count outside its supported range must be rejected at commit.
  // Only the rejection direction is asserted here: an accepted count additionally has to satisfy the
  // separate input/output channel-count rule, which the other tests already cover.
  for (size_t a = 0; a < cfg.aovs.size(); ++a)
  {
    for (int c = 1; c <= 4; ++c)
    {
      if (c >= cfg.aovs[a].minChannels && c <= cfg.aovs[a].maxChannels)
        continue;

      DYNAMIC_SECTION(cfg.aovs[a].name << " with " << c << " channel(s)")
      {
        FilterRef filter = device.newFilter(cfg.type);
        REQUIRE(bool(filter));

        std::vector<std::shared_ptr<ImageBuffer>> inputs;
        for (size_t i = 0; i < cfg.aovs.size(); ++i)
        {
          const AOVDesc& aov = cfg.aovs[i];
          auto image = makeConstImage(device, inW, inH, (i == a) ? c : aov.channels,
                                      DataType::Float16, aov.value);
          inputs.push_back(image);
          setFilterImage(filter, aov.name, image);
        }

        auto output = makeConstImage(device, inW * cfg.upscale, inH * cfg.upscale, 3,
                                     DataType::Float16, 0.f);
        setFilterImage(filter, "output", output);

        if (cfg.temporal)
          setTemporalParams(filter, cfg);
        REQUIRE(device.getError() == Error::None);

        filter.commit();
        REQUIRE(device.getError() == Error::InvalidOperation);
      }
    }
  }
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("input image size mismatch", "[input_size]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));
  const int W = 192; // output resolution
  const int H = 128;
  const int inW = W / cfg.upscale;
  const int inH = H / cfg.upscale;

  DeviceRef device = makeAndCommitDevice();

  // All input AOVs must share one resolution: binding any of them at a different size must be
  // rejected at commit, rather than silently sampling out of bounds.
  for (size_t a = 0; a < cfg.aovs.size(); ++a)
  {
    for (int axis = 0; axis < 2; ++axis)
    {
      DYNAMIC_SECTION(cfg.aovs[a].name << (axis == 0 ? " wider" : " taller"))
      {
        FilterRef filter = device.newFilter(cfg.type);
        REQUIRE(bool(filter));

        std::vector<std::shared_ptr<ImageBuffer>> inputs;
        for (size_t i = 0; i < cfg.aovs.size(); ++i)
        {
          const AOVDesc& aov = cfg.aovs[i];
          const int w = inW + ((i == a && axis == 0) ? 8 : 0);
          const int h = inH + ((i == a && axis == 1) ? 8 : 0);
          auto image = makeConstImage(device, w, h, aov.channels, DataType::Float16, aov.value);
          inputs.push_back(image);
          setFilterImage(filter, aov.name, image);
        }

        auto output = makeConstImage(device, inW * cfg.upscale, inH * cfg.upscale, 3,
                                     DataType::Float16, 0.f);
        setFilterImage(filter, "output", output);

        if (cfg.temporal)
          setTemporalParams(filter, cfg);
        REQUIRE(device.getError() == Error::None);

        filter.commit();
        REQUIRE(device.getError() == Error::InvalidOperation);
      }
    }
  }
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("upscaling factor", "[upscale]")
{
  const FilterConfig cfg = getFilterConfigs().front(); // temporal filter
  REQUIRE(cfg.temporal);

  DeviceRef device = makeAndCommitDevice();

  // Any fractional factor between 1x and 3x is supported (including floor rounding at 3x)
  SECTION("supported factors")
  {
    struct Case { int inW, inH, outW, outH; bool execute; };
    const Case cases[] = {
      { 64,  48,   64,   48, true},  // 1x
      { 64,  48,   80,   60, true},  // 1.25x
      { 64,  48,   89,   67, true},  // ~1.39x
      { 64,  48,   96,   72, true},  // 1.5x
      { 64,  48,  109,   82, true},  // ~1.7x
      { 64,  48,  128,   96, true},  // 2x
      { 64,  48,  160,  120, true},  // 2.5x
      { 64,  48,  192,  144, true},  // 3x
      {853, 480, 2560, 1440, false}, // 1440p / 3 (rounded/floored)
      {426, 240, 1280,  720, false}, // 720p / 3 (floored)
    };

    for (const Case& c : cases)
    {
      DYNAMIC_SECTION(c.inW << "x" << c.inH << " -> " << c.outW << "x" << c.outH)
      {
        FilterRef filter = device.newFilter(cfg.type);
        REQUIRE(bool(filter));
        auto inputs = configureFilter(device, filter, cfg, c.inW, c.inH);
        auto output = makeConstImage(device, c.outW, c.outH, 3, DataType::Float16, 0.f);
        setFilterImage(filter, "output", output);

        filter.commit();
        REQUIRE(device.getError() == Error::None);
        if (c.execute)
        {
          filter.execute();
          REQUIRE(device.getError() == Error::None);
        }
      }
    }
  }

  // Output smaller than input, exceeding 3x, or upscaling from an empty axis must be rejected
  SECTION("unsupported factors")
  {
    struct Case { int inW, inH, outW, outH; };
    const Case cases[] = {
      { 64,  48,   63,   48}, // < 1x (width)
      { 64,  48,   64,   47}, // < 1x (height)
      { 64,  48,  195,  144}, // > 3x (width)
      { 64,  48,  192,  147}, // > 3x (height)
      { 64,  48,  256,  192}, // 4x
      {852, 480, 2560, 1440}, // exceeds 1440p / 3
      {425, 240, 1280,  720}, // exceeds 720p / 3
      {639, 360, 1920, 1080}, // exceeds 1080p / 3
      {  0,  48,    1,   48}, // empty input width -> non-empty output
      { 64,   0,   64,    1}, // empty input height -> non-empty output
    };

    for (const Case& c : cases)
    {
      DYNAMIC_SECTION(c.inW << "x" << c.inH << " -> " << c.outW << "x" << c.outH)
      {
        FilterRef filter = device.newFilter(cfg.type);
        REQUIRE(bool(filter));
        auto inputs = configureFilter(device, filter, cfg, c.inW, c.inH);
        auto output = makeConstImage(device, c.outW, c.outH, 3, DataType::Float16, 0.f);
        setFilterImage(filter, "output", output);

        filter.commit();
        REQUIRE(device.getError() == Error::InvalidOperation);
      }
    }
  }
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("async filter", "[async_filter]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));

  // Use a small image (one tile) to avoid potential blocking when filtering asynchronously on GPUs
  const int W = 799; // output resolution
  const int H = 601;
  const int IW = W / cfg.upscale;
  const int IH = H / cfg.upscale;

  DeviceRef device = makeAndCommitDevice();

  FilterRef filter = device.newFilter(cfg.type);
  REQUIRE(bool(filter));

  auto inputs = configureFilter(device, filter, cfg, IW, IH);
  auto output = makeImage(device, IW * cfg.upscale, IH * cfg.upscale, 3, DataType::Float16);
  setFilterImage(filter, "output", output);

  filter.commit();
  REQUIRE(device.getError() == Error::None);

  // Measure blocking filter time
  double blockingTime = std::numeric_limits<double>::infinity();
  for (int i = 0; i < 4; ++i)
  {
    Timer timer;
    filter.execute();
    blockingTime = min(blockingTime, timer.query());
    REQUIRE(device.getError() == Error::None);
  }

  // Measure async filter time
  double asyncTime = std::numeric_limits<double>::infinity();
  for (int i = 0; i < 3; ++i)
  {
    Timer timer;
    filter.executeAsync();
    asyncTime = min(asyncTime, timer.query());
    REQUIRE(device.getError() == Error::None);
  }
  REQUIRE(asyncTime < blockingTime / 2.); // async shouldn't block for long

  // Change filter parameters without manually syncing first. Rebind color to a new image (kept
  // alive alongside the in-flight ones) and change a parameter; the commit must sync implicitly.
  auto newColor = makeConstImage(device, IW, IH, cfg.aovs[0].channels, DataType::Float16,
                                 cfg.aovs[0].value);
  inputs.push_back(newColor);
  setFilterImage(filter, cfg.aovs[0].name, newColor);
  if (cfg.temporal)
    toggleHwDepth(filter, cfg);

  filter.commit();
  REQUIRE(device.getError() == Error::None);

  for (int i = 0; i < 2; ++i)
    filter.executeAsync();

  device.sync();
  REQUIRE(device.getError() == Error::None);

  filter.executeAsync();

  // Release filter without manually syncing first
  filter.release();

  REQUIRE(device.getError() == Error::None);
}

// -------------------------------------------------------------------------------------------------

void imageSizeTest(DeviceRef& device, const FilterConfig& cfg, int W, int H, bool execute = true)
{
  FilterRef filter = device.newFilter(cfg.type);
  REQUIRE(bool(filter));

  const int IW = W / cfg.upscale; // W, H are output resolutions
  const int IH = H / cfg.upscale;
  auto inputs = configureFilter(device, filter, cfg, IW, IH);
  auto output = makeImage(device, IW * cfg.upscale, IH * cfg.upscale, 3, DataType::Float16);
  setFilterImage(filter, "output", output);

  filter.commit();
  REQUIRE(device.getError() == Error::None);

  if (execute)
  {
    filter.execute();
    REQUIRE(device.getError() == Error::None);
  }
}

TEST_CASE("image size", "[size]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));

  DeviceRef device = makeAndCommitDevice();

  SECTION("image size: 0x0")
  {
    imageSizeTest(device, cfg, 0, 0);
  }

  SECTION("image size: [0,1]x[0,1]")
  {
    imageSizeTest(device, cfg, 0, 1);
    imageSizeTest(device, cfg, 1, 0);
  }

  SECTION("image size: [1,2]x[1,2]")
  {
    imageSizeTest(device, cfg, 1, 1);
    imageSizeTest(device, cfg, 1, 2);
    imageSizeTest(device, cfg, 2, 1);
    imageSizeTest(device, cfg, 2, 2);
  }

  SECTION("image size: 8192x4320")
  {
    imageSizeTest(device, cfg, 8192, 4320, false);
  }

  // The data of an image must not exceed 4 GB. A 1x2 image spans its row stride plus a pixel, and
  // the filter is not committed, so none of that memory is accessed.
  SECTION("image data size: 4 GB")
  {
    FilterRef filter = device.newFilter(cfg.type);
    REQUIRE(bool(filter));
    BufferRef buffer = device.newBuffer(64);
    REQUIRE(device.getError() == Error::None);

    filter.setImage("color", buffer, Format::Float, 1, 2, 0, 0, size_t(UINT32_MAX) - 3);
    REQUIRE(device.getError() == Error::InvalidArgument);

    // An image set from a pointer is not bounds checked (not supported on Metal)
    char* data = static_cast<char*>(buffer.getData());
    if (device.get<DeviceType>("type") != DeviceType::Metal && data)
    {
      filter.setImage("color", data, Format::Float, 1, 2, 0, 0, size_t(UINT32_MAX) - 7);
      REQUIRE(device.getError() == Error::None);
      filter.setImage("color", data, Format::Float, 1, 2, 0, 0, size_t(UINT32_MAX) - 3);
      REQUIRE(device.getError() == Error::InvalidArgument);
    }
  }
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("image alignment", "[image_alignment]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));
  const int W = 16;
  const int H = 8;

  DeviceRef device = makeAndCommitDevice();
  FilterRef filter = device.newFilter(cfg.type);
  REQUIRE(bool(filter));

  // Large enough for every offset and stride below
  BufferRef buffer = device.newBuffer(size_t(H) * W * 32);
  REQUIRE(device.getError() == Error::None);

  // The byte offset and the strides must be multiples of the size of a channel value: 4 bytes for
  // FLOAT, 2 bytes for HALF formats
  SECTION("aligned byte offset and strides")
  {
    filter.setImage("color", buffer, Format::Float3, W, H, 4, 16, W * 16 + 4);
    REQUIRE(device.getError() == Error::None);
    filter.setImage("color", buffer, Format::Half, W, H, 2, 6, W * 6 + 2);
    REQUIRE(device.getError() == Error::None);
  }

  SECTION("misaligned byte offset")
  {
    filter.setImage("color", buffer, Format::Float3, W, H, 2);
    REQUIRE(device.getError() == Error::InvalidArgument);
    filter.setImage("color", buffer, Format::Half3, W, H, 1);
    REQUIRE(device.getError() == Error::InvalidArgument);
  }

  SECTION("misaligned pixel stride")
  {
    filter.setImage("color", buffer, Format::Float3, W, H, 0, 14);
    REQUIRE(device.getError() == Error::InvalidArgument);
    filter.setImage("color", buffer, Format::Half3, W, H, 0, 7);
    REQUIRE(device.getError() == Error::InvalidArgument);
  }

  SECTION("misaligned row stride")
  {
    filter.setImage("color", buffer, Format::Float3, W, H, 0, 0, W * 12 + 2);
    REQUIRE(device.getError() == Error::InvalidArgument);
    filter.setImage("color", buffer, Format::Half, W, H, 0, 0, W * 2 + 1);
    REQUIRE(device.getError() == Error::InvalidArgument);
  }

  SECTION("misaligned shared image pointer")
  {
    // The buffer's data pointer is accessible to the device (not supported on Metal)
    char* data = static_cast<char*>(buffer.getData());
    if (device.get<DeviceType>("type") != DeviceType::Metal && data)
    {
      filter.setImage("color", data + 2, Format::Float3, W, H);
      REQUIRE(device.getError() == Error::InvalidArgument);
      filter.setImage("color", data + 4, Format::Float3, W, H);
      REQUIRE(device.getError() == Error::None);
    }
  }
}

// -------------------------------------------------------------------------------------------------

// Returns whether the channels of every pixel are equal, apart from rounding errors
bool isGray(const std::shared_ptr<ImageBuffer>& image)
{
  image->toHost();
  const size_t C = image->getC();
  for (size_t i = 0; i < image->getSize(); ++i)
  {
    const float ref = image->get(i - i % C); // first channel of the pixel
    if (std::abs(image->get(i) - ref) > 0.01f * ref)
      return false;
  }
  return true;
}

// Every step-th pixel of a random gray color with C channels, like the output, is set to the (possibly
// non-finite) value in the last channel, and to the value it must be sanitized to in the others. The
// filter applies the same weights to all channels, thus the output must be gray too.
void sanitizationTest(DeviceRef& device, const FilterConfig& cfg, int C, int step,
                      float value, float sanitizedValue)
{
  INFO("channels " << C << ", step " << step << ", value " << value);

  const int W = 191; // output resolution
  const int H = 347;
  const int IW = W / cfg.upscale;
  const int IH = H / cfg.upscale;

  FilterRef filter = device.newFilter(cfg.type);
  REQUIRE(bool(filter));

  // Bind valid AOVs, then replace the color. Only color is fuzzed -- the temporal filter's geometric
  // AOVs (depth, motion) drive reprojection and are not pixel-sanitized.
  auto inputs = configureFilter(device, filter, cfg, IW, IH, DataType::Float32);
  Random rng;
  auto color = makeImage(device, IW, IH, C);
  for (int i = 0; i < IW * IH; ++i)
  {
    const float gray = rng.getFloat();
    for (int c = 0; c < C; ++c)
      color->set(size_t(i * C + c), (i % step != 0) ? gray : (c == C - 1) ? value : sanitizedValue);
  }
  color->toDevice();
  setFilterImage(filter, "color", color);
  auto output = makeConstImage(device, IW * cfg.upscale, IH * cfg.upscale, C, DataType::Float32,
                               -1000.f);
  setFilterImage(filter, "output", output);

  filter.commit();
  REQUIRE(device.getError() == Error::None);

  filter.execute();
  REQUIRE(device.getError() == Error::None);

  REQUIRE(isBetween(output, 0.f, std::numeric_limits<float>::max())); // finite, non-negative
  REQUIRE(isGray(output));
}

TEST_CASE("image sanitization", "[sanitization]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));
  const int C = GENERATE(3, 4);    // without and with alpha
  const int step = GENERATE(1, 7); // every pixel and scattered pixels

  DeviceRef device = makeAndCommitDevice();

  // HDR and LDR colors are treated equally (values above 1 are always valid), so the output is
  // checked only against the HDR range
  SECTION("image sanitization")
  {
    const float maxValue = 65504.f; // largest finite FP16 value
    sanitizationTest(device, cfg, C, step,  std::numeric_limits<float>::quiet_NaN(), 0.f);
    sanitizationTest(device, cfg, C, step,  std::numeric_limits<float>::infinity(),  maxValue);
    sanitizationTest(device, cfg, C, step, -std::numeric_limits<float>::infinity(),  0.f);
    sanitizationTest(device, cfg, C, step, -100.f, 0.f);
    sanitizationTest(device, cfg, C, step,  10.f,  10.f);
    sanitizationTest(device, cfg, C, step, -2.f,   0.f);
  }
}

// -------------------------------------------------------------------------------------------------

struct Progress
{
  double n;    // current progress
  double nMax; // when to cancel execution
  std::atomic<bool> running; // should the callback be called?

  Progress(double nMax)
    : n(0),
      nMax(nMax),
      running(false) {}
};

// Progress monitor callback function
bool progressCallback(void* userPtr, double n)
{
  Progress* progress = (Progress*)userPtr;
  REQUIRE(progress->running); // callback should be called only while running
  REQUIRE((std::isfinite(n) && n >= 0 && n <= 1)); // n must be between 0 and 1
  REQUIRE(n >= progress->n); // n must not decrease
  progress->n = n;
  return n < progress->nMax; // cancel if reached nMax
}

double progressTest(DeviceRef& device, FilterRef& filter, double nMax = 1000)
{
  Progress progress(nMax);
  filter.setProgressMonitorFunction(progressCallback, &progress);

  filter.commit();
  REQUIRE(device.getError() == Error::None);

  Timer timer;
  progress.running = true;
  filter.execute();
  progress.running = false;
  const double time = timer.query();

  if (nMax <= 1)
  {
    // Execution should be cancelled but it's not guaranteed
    Error error = device.getError();
    REQUIRE((error == Error::None || error == Error::Cancelled));
    REQUIRE((progress.n >= nMax && progress.n <= 1));
  }
  else
  {
    // Execution should be finished
    REQUIRE(device.getError() == Error::None);
    REQUIRE(progress.n == 1); // progress must be 100% at the end
  }

  return time;
}

TEST_CASE("progress monitor", "[progress]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));
  const int W = 1283; // output resolution
  const int H = 727;
  const int IW = W / cfg.upscale;
  const int IH = H / cfg.upscale;

  DeviceRef device = makeAndCommitDevice();
  const bool isCPU = device.get<DeviceType>("type") == DeviceType::CPU;
  REQUIRE(device.getError() == Error::None);

  FilterRef filter = device.newFilter(cfg.type);
  REQUIRE(bool(filter));

  // Progress monitors are not supported on D3D12 and Vulkan
  const DeviceType type = device.get<DeviceType>("type");
  if (type == DeviceType::D3D12 || type == DeviceType::Vulkan)
  {
    filter.setProgressMonitorFunction(progressCallback, nullptr);
    REQUIRE(device.getError() == Error::InvalidOperation);
    return;
  }

  auto inputs = configureFilter(device, filter, cfg, IW, IH);
  auto output = makeImage(device, IW * cfg.upscale, IH * cfg.upscale, 3, DataType::Float16);
  setFilterImage(filter, "output", output);

  //filter.set("maxMemoryMB", 0); // not a parameter of the current filters; forces multiple tiles when reintroduced

  filter.commit();
  REQUIRE(device.getError() == Error::None);

  // Measure filter time without progress monitor
  double refTime = std::numeric_limits<double>::infinity();
  for (int i = 0; i < 4; ++i)
  {
    Timer timer;
    filter.execute();
    refTime = min(refTime, timer.query());
    REQUIRE(device.getError() == Error::None);
  }

  SECTION("progress monitor: finish")
  {
    progressTest(device, filter);
  }

  SECTION("progress monitor: cancel at the middle")
  {
    progressTest(device, filter, 0.5);
  }

  SECTION("progress monitor: cancel early")
  {
    double time = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 3; ++i)
      time = min(time, progressTest(device, filter, 0.1));
    REQUIRE((!isCPU || time < refTime / 2.)); // CPU should be able to cancel quickly
  }

  SECTION("progress monitor: cancel at the beginning")
  {
    double time = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 3; ++i)
      time = min(time, progressTest(device, filter, 0));
    REQUIRE((!isCPU || time < refTime / 2.)); // CPU should be able to cancel quickly
  }

  SECTION("progress monitor: cancel at the end")
  {
    progressTest(device, filter, 1);
  }

  SECTION("progress monitor: cancel around the middle, finish")
  {
    progressTest(device, filter, 0.4);
    progressTest(device, filter);
  }

  SECTION("progress monitor: finish, cancel around the middle")
  {
    progressTest(device, filter);
    progressTest(device, filter, 0.6);
  }
}

// -------------------------------------------------------------------------------------------------

TEST_CASE("user weights", "[user_weights]")
{
  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));

  DeviceRef device = makeAndCommitDevice();

  FilterRef filter = device.newFilter(cfg.type);
  REQUIRE(bool(filter));

  const int W = 23; // output resolution
  const int H = 99;
  const int IW = W / cfg.upscale;
  const int IH = H / cfg.upscale;
  auto inputs = configureFilter(device, filter, cfg, IW, IH);
  auto output = makeImage(device, IW * cfg.upscale, IH * cfg.upscale, 3, DataType::Float16);
  setFilterImage(filter, "output", output);

  REQUIRE(device.getError() == Error::None);

  std::vector<uint8_t> data(900);
  Random rng;
  for (size_t i = 0; i < data.size(); ++i)
    data[i] = uint8_t(rng.getUInt());

  SECTION("invalid parameter name")
  {
    filter.setData(nullptr, data.data(), data.size());
    REQUIRE(device.getError() == Error::InvalidArgument);

    filter.commit();
    REQUIRE(device.getError() == Error::None);
  }

  SECTION("nullptr data")
  {
    filter.setData("weights", nullptr, 0);
    REQUIRE(device.getError() == Error::None);
    filter.setData("weights", nullptr, data.size());
    REQUIRE(device.getError() == Error::InvalidArgument);

    filter.commit();
    REQUIRE(device.getError() == Error::None);
  }

  SECTION("invalid data")
  {
    filter.setData("weights", data.data(), data.size());
    REQUIRE(device.getError() == Error::None);

    filter.commit();
    REQUIRE(device.getError() == Error::InvalidOperation);
  }
}

// -------------------------------------------------------------------------------------------------

#if defined(OIDN_DEVICE_D3D12)

using Microsoft::WRL::ComPtr;

// D3D12 objects of the application
struct D3D12App
{
  ComPtr<ID3D12Device> device;
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12CommandAllocator> allocator;
  ComPtr<ID3D12GraphicsCommandList> commandList;
  ComPtr<ID3D12Fence> fence;
  uint64_t fenceValue = 0;

  // Creates the objects on the first adapter supported by Open Image Denoise
  D3D12App()
  {
    ComPtr<IDXGIFactory4> factory;
    REQUIRE(SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))));
    ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0; !device && factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i)
    {
      if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))) &&
          !isD3D12DeviceSupported(device.Get()))
        device.Reset();
    }
    REQUIRE(device);

    D3D12_COMMAND_QUEUE_DESC queueDesc{};
    queueDesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    REQUIRE(SUCCEEDED(device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue))));
    REQUIRE(SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))));
    REQUIRE(SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
                                                IID_PPV_ARGS(&commandList))));
    REQUIRE(SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))));
  }

  // Executes the recorded commands, waits for them to complete, and reopens the command list
  void executeAndWait()
  {
    REQUIRE(SUCCEEDED(commandList->Close()));
    ID3D12CommandList* commandLists[] = {commandList.Get()};
    queue->ExecuteCommandLists(1, commandLists);
    REQUIRE(SUCCEEDED(queue->Signal(fence.Get(), ++fenceValue)));
    REQUIRE(SUCCEEDED(fence->SetEventOnCompletion(fenceValue, nullptr))); // blocks
    REQUIRE(SUCCEEDED(allocator->Reset()));
    REQUIRE(SUCCEEDED(commandList->Reset(allocator.Get(), nullptr)));
  }

  // Creates a buffer and records its transition to the UNORDERED_ACCESS state
  ComPtr<ID3D12Resource> newBuffer(size_t byteSize)
  {
    D3D12_HEAP_PROPERTIES heapProps{};
    heapProps.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = byteSize;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> resource;
    REQUIRE(SUCCEEDED(device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &desc,
                                                      D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                      IID_PPV_ARGS(&resource))));

    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = resource.Get();
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    commandList->ResourceBarrier(1, &barrier);
    return resource;
  }
};

TEST_CASE("D3D12 interop", "[d3d12]")
{
  if (deviceType != DeviceType::D3D12)
    return;

  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));
  const int IW = 97;
  const int IH = 61;
  const int OW = IW * cfg.upscale;
  const int OH = IH * cfg.upscale;

  D3D12App app;

  DeviceRef device = newD3D12Device(app.device.Get());
  REQUIRE(bool(device));
  device.commit();
  REQUIRE(device.getError() == Error::None);

  // Reference filter executed on the internal queue
  FilterRef refFilter = device.newFilter(cfg.type);
  REQUIRE(bool(refFilter));
  auto inputs = configureFilter(device, refFilter, cfg, IW, IH);
  auto refOutput = makeImage(device, OW, OH, 3, DataType::Float16);
  setFilterImage(refFilter, "output", refOutput);
  refFilter.commit();
  REQUIRE(device.getError() == Error::None);

  // Filter with the same inputs recorded into the command list, writing into a buffer of the application
  ComPtr<ID3D12Resource> outputResource = app.newBuffer(refOutput->getByteSize());
  app.executeAndWait();
  BufferRef outputBuffer = device.newD3D12Buffer(outputResource.Get());
  REQUIRE(device.getError() == Error::None);
  REQUIRE(outputBuffer.getSize() == refOutput->getByteSize());
  REQUIRE(outputBuffer.getStorage() == Storage::Device);

  FilterRef filter = device.newFilter(cfg.type);
  REQUIRE(bool(filter));
  for (size_t i = 0; i < cfg.aovs.size(); ++i)
    setFilterImage(filter, cfg.aovs[i].name, inputs[i]);
  if (cfg.temporal)
    setTemporalParams(filter, cfg);
  filter.setImage("output", outputBuffer, refOutput->getFormat(), OW, OH);
  filter.commit();
  REQUIRE(device.getError() == Error::None);

  SECTION("record matches internal execution")
  {
    std::vector<char> output(refOutput->getByteSize());
    for (int frame = 0; frame < 3; ++frame)
    {
      refFilter.execute();
      REQUIRE(device.getError() == Error::None);
      refOutput->toHost();

      filter.executeAsync(app.commandList.Get());
      REQUIRE(device.getError() == Error::None);
      app.executeAndWait();

      outputBuffer.read(0, output.size(), output.data());
      REQUIRE(device.getError() == Error::None);
      REQUIRE(memcmp(output.data(), refOutput->getHostData(), output.size()) == 0);
    }

    device.sync();
    REQUIRE(device.getError() == Error::None);
  }

  SECTION("invalid command list")
  {
    filter.executeAsync(static_cast<ID3D12GraphicsCommandList*>(nullptr));
    REQUIRE(device.getError() == Error::InvalidArgument);
  }

  SECTION("null filter")
  {
    oidnExecuteD3D12FilterAsync(nullptr, app.commandList.Get());
    REQUIRE(getError() == Error::InvalidArgument);
  }

  SECTION("invalid shared buffers")
  {
    device.newD3D12Buffer(nullptr);
    REQUIRE(device.getError() == Error::InvalidArgument);

    char data[16];
    device.newBuffer(data, sizeof(data));
    REQUIRE(device.getError() == Error::InvalidArgument);
  }
}

#endif // defined(OIDN_DEVICE_D3D12)

#if defined(OIDN_TEXTURE)

// Copies the image to the position (x, y) of a larger image
void copyImage(const ImageBuffer& src, ImageBuffer& dst, size_t x, size_t y)
{
  for (size_t h = 0; h < src.getH(); ++h)
  {
    for (size_t w = 0; w < src.getW(); ++w)
    {
      for (size_t c = 0; c < src.getC(); ++c)
        dst.set(y + h, x + w, c, src.get(h, w, c));
    }
  }
}

// Returns an image larger than the specified one by the border in both dimensions, which holds the
// image at the position (x, y) and the specified value elsewhere
std::shared_ptr<ImageBuffer> makeBorderImage(DeviceRef& device, const ImageBuffer& image, int border,
                                             size_t x, size_t y, float value)
{
  auto borderImage = makeConstImage(device, int(image.getW()) + border, int(image.getH()) + border,
                                    int(image.getC()), image.getDataType(), value);
  copyImage(image, *borderImage, x, y);
  return borderImage;
}

// Random input images of a filter config and an output image, in buffers and in textures. With a
// border, the images are regions of textures larger by it in both dimensions, at different positions,
// which change with the frame.
struct TextureImages
{
  static constexpr float unwritten = -1.f; // filters do not output negative values

  std::vector<std::shared_ptr<ImageBuffer>> inputs;
  std::vector<std::shared_ptr<TextureContext::Texture>> inputTextures;
  std::shared_ptr<ImageBuffer> output;
  std::shared_ptr<ImageBuffer> textureOutput; // read back from the output texture
  std::shared_ptr<TextureContext::Texture> outputTexture;
  int border;
  int frame = 0;

  TextureImages(DeviceRef& device, TextureContext& context, const FilterConfig& cfg, int IW, int IH,
                int border = 0)
    : border(border)
  {
    for (const AOVDesc& aov : cfg.aovs)
    {
      inputs.push_back(makeRandomImage(device, IW, IH, aov.channels));
      inputTextures.push_back(context.newTexture(*makeImage(device, IW + border, IH + border, aov.channels),
                                                 false));
    }
    const int C = cfg.aovs[0].channels; // the output has the channels of the color
    output = makeImage(device, IW * cfg.upscale, IH * cfg.upscale, C);
    textureOutput = makeImage(device, IW * cfg.upscale + border, IH * cfg.upscale + border, C);
    outputTexture = context.newTexture(*textureOutput, true);
    write(device, context);
  }

  // Position of image i in its texture, where the output image follows the input images
  size_t getX(size_t i) const { return (3 * i + 2 * frame + 1) % (border + 1); }
  size_t getY(size_t i) const { return (5 * i + 3 * frame + 2) % (border + 1); }

  // Writes the input images to their textures, with NaN around them, and a value that filters do not
  // output to the output texture
  void write(DeviceRef& device, TextureContext& context)
  {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (size_t i = 0; i < inputs.size(); ++i)
      context.write(*inputTextures[i], *makeBorderImage(device, *inputs[i], border, getX(i), getY(i), nan));
    context.write(*outputTexture,
                  *makeConstImage(device, int(textureOutput->getW()), int(textureOutput->getH()),
                                  int(textureOutput->getC()), textureOutput->getDataType(), unwritten));
  }

  // Returns whether the output texture, read back, holds the output image at its position and was not
  // written elsewhere
  bool isTextureOutputEqual(DeviceRef& device) const
  {
    const size_t i = inputs.size();
    auto expected = makeBorderImage(device, *output, border, getX(i), getY(i), unwritten);
    return memcmp(expected->getHostData(), textureOutput->getHostData(), expected->getByteSize()) == 0;
  }
};

void setFilterBuffers(FilterRef& filter, const FilterConfig& cfg, const TextureImages& images)
{
  for (size_t i = 0; i < cfg.aovs.size(); ++i)
    setFilterImage(filter, cfg.aovs[i].name, images.inputs[i]);
  setFilterImage(filter, "output", images.output);
}

void setFilterTextures(DeviceRef& device, TextureContext& context, FilterRef& filter, const FilterConfig& cfg,
                       const TextureImages& images)
{
  // Without a border, the images are the whole textures, which is the default region
  auto setTexture = [&](const char* name, const TextureContext::Texture& texture, const ImageBuffer& image,
                        size_t i)
  {
    TextureRef sharedTexture = context.shareTexture(device, texture, int(image.getC()));
    if (images.border > 0)
      filter.setImage(name, sharedTexture, images.getX(i), images.getY(i), image.getW(), image.getH());
    else
      filter.setImage(name, sharedTexture);
  };

  for (size_t i = 0; i < cfg.aovs.size(); ++i)
    setTexture(cfg.aovs[i].name, *images.inputTextures[i], *images.inputs[i], i);
  setTexture("output", *images.outputTexture, *images.output, cfg.aovs.size());
}

// Executes the filters and requires the output texture to be identical to the output image
void checkTextureOutput(DeviceRef& device, TextureContext& context, FilterRef& bufferFilter,
                        FilterRef& textureFilter, TextureImages& images)
{
  bufferFilter.execute();
  textureFilter.execute();
  REQUIRE(device.getError() == Error::None);
  images.output->toHost();
  context.read(*images.outputTexture, *images.textureOutput);
  REQUIRE(images.isTextureOutputEqual(device));
}

// Denoises the images in buffers and in textures for a few frames and requires identical outputs.
// With a border, the images move in their textures every frame, which must not reset the history.
void checkTextureImages(DeviceRef& device, TextureContext& context, const FilterConfig& cfg,
                        FilterRef& bufferFilter, FilterRef& textureFilter, TextureImages& images)
{
  setFilterBuffers(bufferFilter, cfg, images);
  bufferFilter.commit();
  REQUIRE(device.getError() == Error::None);

  for (images.frame = 0; images.frame < 3; ++images.frame)
  {
    if (images.border > 0)
      images.write(device, context);
    if (images.frame == 0 || images.border > 0)
    {
      setFilterTextures(device, context, textureFilter, cfg, images);
      textureFilter.commit();
      REQUIRE(device.getError() == Error::None);
    }
    checkTextureOutput(device, context, bufferFilter, textureFilter, images);
  }
}

TEST_CASE("textures", "[texture]")
{
  if (deviceType != DeviceType::D3D12 && deviceType != DeviceType::Vulkan && deviceType != DeviceType::SYCL)
    return;

  const FilterConfig cfg = GENERATE(from_range(getFilterConfigsWithSpatial()));

  std::unique_ptr<TextureContext> context = newTextureContext(deviceType);
  DeviceRef device = context->newDevice();
  REQUIRE(bool(device));
  device.commit();
  REQUIRE(device.getError() == Error::None);
  if (deviceType == DeviceType::SYCL && !device.get<bool>("textureSupported"))
    return; // not supported by all architectures
  REQUIRE(device.get<bool>("textureSupported"));

  FilterRef bufferFilter = device.newFilter(cfg.type);
  FilterRef textureFilter = device.newFilter(cfg.type);
  REQUIRE(bool(bufferFilter));
  REQUIRE(bool(textureFilter));
  if (cfg.temporal)
  {
    for (FilterRef* filter : {&bufferFilter, &textureFilter})
      setTemporalParams(*filter, cfg);
  }

  SECTION("textures match buffers")
  {
    // Resizes the filters through sizes that need padding, then reuses the textures of the first size
    const int sizes[][2] = {{97, 61}, {1, 1}, {7, 5}, {161, 89}};
    std::vector<std::unique_ptr<TextureImages>> images;
    for (const auto& size : sizes)
    {
      images.push_back(std::make_unique<TextureImages>(device, *context, cfg, size[0], size[1]));
      checkTextureImages(device, *context, cfg, bufferFilter, textureFilter, *images.back());
    }
    checkTextureImages(device, *context, cfg, bufferFilter, textureFilter, *images.front());
  }

  SECTION("texture regions match buffers")
  {
    const int sizes[][2] = {{97, 61}, {1, 1}, {7, 5}};
    for (const auto& size : sizes)
    {
      TextureImages images(device, *context, cfg, size[0], size[1], 7);
      checkTextureImages(device, *context, cfg, bufferFilter, textureFilter, images);
    }
  }

  SECTION("exposure texture matches value")
  {
    // The exposure is the first channel of a pixel of a larger texture, at another position every frame
    TextureImages images(device, *context, cfg, 97, 61);
    setFilterBuffers(bufferFilter, cfg, images);
    setFilterTextures(device, *context, textureFilter, cfg, images);
    for (DataType dataType : {DataType::Float32, DataType::Float16})
    {
      for (int C : {1, 4})
      {
        auto exposures = makeConstImage(device, 3, 2, C, dataType, std::numeric_limits<float>::quiet_NaN());
        std::shared_ptr<TextureContext::Texture> texture = context->newTexture(*exposures, false);
        for (size_t frame = 0; frame < 3; ++frame)
          exposures->set(frame % 2, frame, 0, 0.25f + 1.5f * float(frame));
        context->write(*texture, *exposures);
        for (size_t frame = 0; frame < 3; ++frame)
        {
          bufferFilter.set("exposure", 0.25f + 1.5f * float(frame));
          textureFilter.setImage("exposure", context->shareTexture(device, *texture, 1),
                                 frame, frame % 2, 1, 1);
          bufferFilter.commit();
          textureFilter.commit();
          REQUIRE(device.getError() == Error::None);
          checkTextureOutput(device, *context, bufferFilter, textureFilter, images);
        }
      }
    }

    // The values and the autoexposure must work with textures too
    for (const std::optional<float> exposure : {std::optional<float>(), std::optional<float>(0.5f)})
    {
      for (FilterRef* filter : {&bufferFilter, &textureFilter})
      {
        if (exposure)
          filter->set("exposure", *exposure);
        else
          filter->unset("exposure");
        filter->commit();
      }
      checkTextureOutput(device, *context, bufferFilter, textureFilter, images);
    }

    // The images must be either all textures or all buffers
    auto exposure = makeConstImage(device, 1, 1, 1);
    setFilterImage(textureFilter, "exposure", exposure);
    textureFilter.commit();
    REQUIRE(device.getError() == Error::InvalidOperation);
    std::shared_ptr<TextureContext::Texture> texture = context->newTexture(*exposure, false);
    bufferFilter.setImage("exposure", context->shareTexture(device, *texture, 1));
    bufferFilter.commit();
    REQUIRE(device.getError() == Error::InvalidOperation);
  }

  SECTION("texture channels match buffers")
  {
    // Images with the other supported channel counts, including fewer than the 3 that the filters read
    for (size_t a = 0; a < cfg.aovs.size(); ++a)
    {
      for (int c = cfg.aovs[a].minChannels; c <= cfg.aovs[a].maxChannels; ++c)
      {
        if (c == cfg.aovs[a].channels)
          continue;
        FilterConfig channelCfg = cfg;
        channelCfg.aovs[a].channels = c;
        TextureImages images(device, *context, channelCfg, 97, 61);
        checkTextureImages(device, *context, channelCfg, bufferFilter, textureFilter, images);
      }
    }
  }

  SECTION("images in the same texture")
  {
    // The first two input images, which have the same number of channels, are side by side in a
    // texture. Random images of the same size are identical, so the second one gets a different range.
    const int IW = 97, IH = 61;
    TextureImages images(device, *context, cfg, IW, IH);
    images.inputs[1] = makeRandomImage(device, IW, IH, cfg.aovs[1].channels, DataType::Float32, 0.f, 0.5f);
    auto atlas = makeImage(device, 2 * IW, IH, cfg.aovs[0].channels);
    copyImage(*images.inputs[0], *atlas, 0, 0);
    copyImage(*images.inputs[1], *atlas, IW, 0);
    std::shared_ptr<TextureContext::Texture> atlasTexture = context->newTexture(*atlas, false);
    context->write(*atlasTexture, *atlas);

    setFilterBuffers(bufferFilter, cfg, images);
    setFilterTextures(device, *context, textureFilter, cfg, images);
    TextureRef sharedAtlas = context->shareTexture(device, *atlasTexture, cfg.aovs[0].channels);
    textureFilter.setImage(cfg.aovs[0].name, sharedAtlas, 0, 0, IW, IH);
    textureFilter.setImage(cfg.aovs[1].name, sharedAtlas, IW); // extends to the right and bottom edges
    bufferFilter.commit();
    textureFilter.commit();
    REQUIRE(device.getError() == Error::None);
    checkTextureOutput(device, *context, bufferFilter, textureFilter, images);
  }

  SECTION("invalid textures")
  {
    TextureImages images(device, *context, cfg, 7, 5);

  #if defined(OIDN_DEVICE_D3D12)
    if (deviceType == DeviceType::D3D12)
    {
      D3D12TextureContext& d3d12Context = static_cast<D3D12TextureContext&>(*context);
      ID3D12Resource* output = static_cast<D3D12TextureContext::D3D12Texture&>(*images.outputTexture).resource.Get();

      device.newD3D12Texture(nullptr);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newD3D12Texture(output, 5);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newD3D12Texture(output, -1);
      REQUIRE(device.getError() == Error::InvalidArgument);

      auto newResource = [&](const D3D12_RESOURCE_DESC& desc)
      {
        D3D12_HEAP_PROPERTIES heapProps{};
        heapProps.Type = D3D12_HEAP_TYPE_DEFAULT;
        ComPtr<ID3D12Resource> resource;
        REQUIRE(SUCCEEDED(d3d12Context.getDevice()->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &desc,
                                                                            D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                                            IID_PPV_ARGS(&resource))));
        return resource;
      };

      D3D12_RESOURCE_DESC desc = output->GetDesc();
      desc.Format = DXGI_FORMAT_R32G32B32A32_UINT;
      device.newD3D12Texture(newResource(desc).Get());
      REQUIRE(device.getError() == Error::InvalidArgument);

      desc = output->GetDesc();
      desc.DepthOrArraySize = 2;
      device.newD3D12Texture(newResource(desc).Get());
      REQUIRE(device.getError() == Error::InvalidArgument);
    }
  #endif

  #if defined(OIDN_DEVICE_VULKAN)
    if (deviceType == DeviceType::Vulkan)
    {
      const auto& output = static_cast<VulkanTextureContext::VulkanTexture&>(*images.outputTexture);

      device.newVulkanTexture(nullptr, output.image, output.format, output.width, output.height);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newVulkanTexture(output.view, nullptr, output.format, output.width, output.height);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newVulkanTexture(output.view, output.image, output.format, output.width, output.height, 5);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newVulkanTexture(output.view, output.image, output.format, output.width, output.height, -1);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newVulkanTexture(output.view, output.image, VK_FORMAT_R32G32B32A32_UINT, output.width, output.height);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newVulkanTexture(output.view, output.image, -1, output.width, output.height);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newVulkanTexture(output.view, output.image, output.format, 0, output.height);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newVulkanTexture(output.view, output.image, output.format, output.width, size_t(1) << 40);
      REQUIRE(device.getError() == Error::InvalidArgument);
    }
  #endif

  #if defined(OIDN_APPS_D3D12_TEXTURES)
    if (deviceType == DeviceType::SYCL)
    {
      D3D12TextureContext& d3d12Context = static_cast<D3D12TextureContext&>(*context);
      ID3D12Resource* output = static_cast<D3D12TextureContext::D3D12Texture&>(*images.outputTexture).resource.Get();
      HANDLE handle = nullptr;
      REQUIRE(SUCCEEDED(d3d12Context.getDevice()->CreateSharedHandle(output, nullptr, GENERIC_ALL, nullptr, &handle)));
      const D3D12_RESOURCE_DESC desc = output->GetDesc();
      const TextureFormat format = D3D12TextureContext::getSharedTextureFormat(desc.Format);
      const size_t W = size_t(desc.Width);
      const size_t H = size_t(desc.Height);
      const ExternalMemoryTypeFlag type = ExternalMemoryTypeFlag::D3D12Resource;

      device.newTexture(type, nullptr, nullptr, format, W, H);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newTexture(type, handle, L"texture", format, W, H);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newTexture(ExternalMemoryTypeFlag::D3D12Heap, handle, nullptr, format, W, H);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newTexture(type, handle, nullptr, TextureFormat::Undefined, W, H);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newTexture(type, handle, nullptr, TextureFormat(-1), W, H);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newTexture(type, handle, nullptr, format, W, H, 5);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newTexture(type, handle, nullptr, format, W, H, -1);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newTexture(type, handle, nullptr, format, 0, H);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newTexture(type, handle, nullptr, format, W, size_t(1) << 40);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newTexture(type, handle, nullptr, format, W * 1000, H);
      REQUIRE(device.getError() == Error::InvalidArgument);
      device.newTexture(type, handle, nullptr, format, W, H * 1000);
      REQUIRE(device.getError() == Error::InvalidArgument);
      REQUIRE(bool(device.newTexture(type, handle, nullptr, format, W, H)));
      REQUIRE(device.getError() == Error::None);
      CloseHandle(handle);
    }
  #endif
  }

  SECTION("invalid texture regions")
  {
    const int IW = 7, IH = 5;
    TextureImages images(device, *context, cfg, IW, IH);
    TextureRef texture = context->shareTexture(device, *images.inputTextures[0],
                                               int(images.inputs[0]->getC()));
    const char* name = cfg.aovs[0].name;
    const size_t maxSize = std::numeric_limits<size_t>::max();

    // Regions touching the edges of the texture
    textureFilter.setImage(name, texture, 0, 0, IW, IH);
    REQUIRE(device.getError() == Error::None);
    textureFilter.setImage(name, texture, IW - 1, IH - 1);
    REQUIRE(device.getError() == Error::None);
    textureFilter.setImage(name, texture, 2, 1, IW - 2, IH - 1);
    REQUIRE(device.getError() == Error::None);

    // Regions outside the texture
    textureFilter.setImage(name, texture, IW);
    REQUIRE(device.getError() == Error::InvalidArgument);
    textureFilter.setImage(name, texture, 0, IH);
    REQUIRE(device.getError() == Error::InvalidArgument);
    textureFilter.setImage(name, texture, 1, 0, IW);
    REQUIRE(device.getError() == Error::InvalidArgument);
    textureFilter.setImage(name, texture, 0, 1, 0, IH);
    REQUIRE(device.getError() == Error::InvalidArgument);
    textureFilter.setImage(name, texture, maxSize);
    REQUIRE(device.getError() == Error::InvalidArgument);
    textureFilter.setImage(name, texture, 0, maxSize);
    REQUIRE(device.getError() == Error::InvalidArgument);
    textureFilter.setImage(name, texture, 1, 0, maxSize);
    REQUIRE(device.getError() == Error::InvalidArgument);
    textureFilter.setImage(name, texture, 0, 1, 0, maxSize);
    REQUIRE(device.getError() == Error::InvalidArgument);
  }

  SECTION("invalid filter textures")
  {
    TextureImages images(device, *context, cfg, 7, 5);
    setFilterTextures(device, *context, textureFilter, cfg, images);
    textureFilter.commit();
    REQUIRE(device.getError() == Error::None);

    setFilterImage(textureFilter, cfg.aovs[0].name, images.inputs[0]);
    textureFilter.commit();
    REQUIRE(device.getError() == Error::InvalidOperation);

    // A D3D12 texture without unordered access is not writable, a Vulkan view is trusted to have the usages
    if (deviceType == DeviceType::D3D12)
    {
      setFilterTextures(device, *context, textureFilter, cfg, images);
      std::shared_ptr<TextureContext::Texture> readOnlyOutput = context->newTexture(*images.output, false);
      textureFilter.setImage("output", context->shareTexture(device, *readOnlyOutput, int(images.output->getC())));
      textureFilter.commit();
      REQUIRE(device.getError() == Error::InvalidOperation);
    }

    // Distinct imports of the same resource into SYCL textures are not detected
    if (deviceType != DeviceType::SYCL)
    {
      setFilterTextures(device, *context, textureFilter, cfg, images);
      textureFilter.setImage(cfg.aovs[0].name,
                             context->shareTexture(device, *images.outputTexture, int(images.inputs[0]->getC())));
      textureFilter.commit();
      REQUIRE(device.getError() == Error::InvalidOperation);
    }

    // An input and the output cannot be regions of the same texture, not even disjoint ones
    {
      const int IW = 7, IH = 5;
      TextureImages regionImages(device, *context, cfg, IW, IH, IW);
      setFilterTextures(device, *context, textureFilter, cfg, regionImages);
      TextureRef texture = context->shareTexture(device, *regionImages.outputTexture,
                                                 int(regionImages.output->getC()));
      textureFilter.setImage(cfg.aovs[0].name, texture, 0, 0, IW, IH);
      textureFilter.setImage("output", texture, IW, 0, IW * cfg.upscale, IH * cfg.upscale);
      textureFilter.commit();
      REQUIRE(device.getError() == Error::InvalidOperation);
    }

    // The filter recovers once the images are valid again
    setFilterTextures(device, *context, textureFilter, cfg, images);
    textureFilter.commit();
    REQUIRE(device.getError() == Error::None);
    textureFilter.execute();
    REQUIRE(device.getError() == Error::None);
  }
}

#endif // defined(OIDN_TEXTURE)

// -------------------------------------------------------------------------------------------------

#if defined(OIDN_DEVICE_VULKAN)

// Vulkan objects of the application
struct VulkanApp
{
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  uint32_t queueFamilyIndex = UINT32_MAX;
  VkQueue queue = VK_NULL_HANDLE;
  VkCommandPool commandPool = VK_NULL_HANDLE;
  VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  std::vector<std::pair<VkBuffer, VkDeviceMemory>> buffers;

  // Creates the objects on the first physical device supported by Open Image Denoise, with a graphics
  // and compute queue like the main queue of a renderer
  VulkanApp()
  {
    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instanceInfo.pApplicationInfo = &appInfo;
    REQUIRE(vkCreateInstance(&instanceInfo, nullptr, &instance) == VK_SUCCESS);

    uint32_t numPhysicalDevices = 0;
    REQUIRE(vkEnumeratePhysicalDevices(instance, &numPhysicalDevices, nullptr) == VK_SUCCESS);
    std::vector<VkPhysicalDevice> physicalDevices(numPhysicalDevices);
    REQUIRE(vkEnumeratePhysicalDevices(instance, &numPhysicalDevices, physicalDevices.data()) == VK_SUCCESS);
    for (VkPhysicalDevice curPhysicalDevice : physicalDevices)
    {
      if (!physicalDevice && isVulkanDeviceSupported(instance, curPhysicalDevice))
        physicalDevice = curPhysicalDevice;
    }
    REQUIRE(physicalDevice);

    uint32_t numQueueFamilies = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &numQueueFamilies, nullptr);
    std::vector<VkQueueFamilyProperties> queueFamilies(numQueueFamilies);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &numQueueFamilies, queueFamilies.data());
    const VkQueueFlags queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    for (uint32_t i = 0; i < numQueueFamilies && queueFamilyIndex == UINT32_MAX; ++i)
    {
      if ((queueFamilies[i].queueFlags & queueFlags) == queueFlags)
        queueFamilyIndex = i;
    }
    REQUIRE(queueFamilyIndex != UINT32_MAX);

    const float queuePriority = 1.f;
    VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = queueFamilyIndex;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &queuePriority;
    VkPhysicalDeviceVulkan12Features features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    features12.bufferDeviceAddress = VK_TRUE;
    VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &features12};
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    REQUIRE(vkCreateDevice(physicalDevice, &deviceInfo, nullptr, &device) == VK_SUCCESS);
    vkGetDeviceQueue(device, queueFamilyIndex, 0, &queue);

    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = queueFamilyIndex;
    REQUIRE(vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool) == VK_SUCCESS);
    VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocInfo.commandPool = commandPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    REQUIRE(vkAllocateCommandBuffers(device, &allocInfo, &commandBuffer) == VK_SUCCESS);
    VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    REQUIRE(vkCreateFence(device, &fenceInfo, nullptr, &fence) == VK_SUCCESS);

    begin();
  }

  ~VulkanApp()
  {
    if (device)
    {
      vkDeviceWaitIdle(device);
      for (const auto& buffer : buffers)
      {
        vkDestroyBuffer(device, buffer.first, nullptr);
        vkFreeMemory(device, buffer.second, nullptr);
      }
      vkDestroyFence(device, fence, nullptr);
      vkDestroyCommandPool(device, commandPool, nullptr);
      vkDestroyDevice(device, nullptr);
    }
    if (instance)
      vkDestroyInstance(instance, nullptr);
  }

  void begin()
  {
    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    REQUIRE(vkBeginCommandBuffer(commandBuffer, &beginInfo) == VK_SUCCESS);
  }

  // Submits the recorded commands, waits for them to complete, and restarts the command buffer
  void executeAndWait()
  {
    REQUIRE(vkEndCommandBuffer(commandBuffer) == VK_SUCCESS);
    VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;
    REQUIRE(vkQueueSubmit(queue, 1, &submitInfo, fence) == VK_SUCCESS);
    REQUIRE(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);
    REQUIRE(vkResetFences(device, 1, &fence) == VK_SUCCESS);
    REQUIRE(vkResetCommandBuffer(commandBuffer, 0) == VK_SUCCESS);
    begin();
  }

  // Creates a device-local buffer with the usages required by Open Image Denoise
  VkBuffer newBuffer(size_t byteSize)
  {
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = byteSize;
    bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                       VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBuffer buffer = VK_NULL_HANDLE;
    REQUIRE(vkCreateBuffer(device, &bufferInfo, nullptr, &buffer) == VK_SUCCESS);

    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device, buffer, &requirements);
    VkPhysicalDeviceMemoryProperties memoryProps{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memoryProps);
    uint32_t memoryTypeIndex = UINT32_MAX;
    for (uint32_t i = 0; i < memoryProps.memoryTypeCount && memoryTypeIndex == UINT32_MAX; ++i)
    {
      if ((requirements.memoryTypeBits & (1u << i)) &&
          (memoryProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
        memoryTypeIndex = i;
    }
    REQUIRE(memoryTypeIndex != UINT32_MAX);

    VkMemoryAllocateFlagsInfo allocFlagsInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    allocFlagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &allocFlagsInfo};
    allocInfo.allocationSize = requirements.size;
    allocInfo.memoryTypeIndex = memoryTypeIndex;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    REQUIRE(vkAllocateMemory(device, &allocInfo, nullptr, &memory) == VK_SUCCESS);
    buffers.emplace_back(buffer, memory);
    REQUIRE(vkBindBufferMemory(device, buffer, memory, 0) == VK_SUCCESS);
    return buffer;
  }
};

TEST_CASE("Vulkan interop", "[vulkan]")
{
  if (deviceType != DeviceType::Vulkan)
    return;

  const FilterConfig cfg = GENERATE(from_range(getFilterConfigs()));
  const int IW = 97;
  const int IH = 61;
  const int OW = IW * cfg.upscale;
  const int OH = IH * cfg.upscale;

  VulkanApp app;

  // The queue of the application is used also as the internal queue, which is not accessed while
  // functions of the device are called
  DeviceRef device = newVulkanDevice(app.instance, app.physicalDevice, app.device,
                                     app.queue, app.queueFamilyIndex);
  REQUIRE(bool(device));
  device.commit();
  REQUIRE(device.getError() == Error::None);

  // Reference filter executed on the internal queue
  FilterRef refFilter = device.newFilter(cfg.type);
  REQUIRE(bool(refFilter));
  auto inputs = configureFilter(device, refFilter, cfg, IW, IH);
  auto refOutput = makeImage(device, OW, OH, 3, DataType::Float16);
  setFilterImage(refFilter, "output", refOutput);
  refFilter.commit();
  REQUIRE(device.getError() == Error::None);

  // Filter with the same inputs recorded into the command buffer, writing into a buffer of the application
  VkBuffer outputVulkanBuffer = app.newBuffer(refOutput->getByteSize());
  BufferRef outputBuffer = device.newVulkanBuffer(outputVulkanBuffer, refOutput->getByteSize());
  REQUIRE(device.getError() == Error::None);
  REQUIRE(outputBuffer.getSize() == refOutput->getByteSize());
  REQUIRE(outputBuffer.getStorage() == Storage::Device);

  FilterRef filter = device.newFilter(cfg.type);
  REQUIRE(bool(filter));
  for (size_t i = 0; i < cfg.aovs.size(); ++i)
    setFilterImage(filter, cfg.aovs[i].name, inputs[i]);
  if (cfg.temporal)
    setTemporalParams(filter, cfg);
  filter.setImage("output", outputBuffer, refOutput->getFormat(), OW, OH);
  filter.commit();
  REQUIRE(device.getError() == Error::None);

  SECTION("record matches internal execution")
  {
    std::vector<char> output(refOutput->getByteSize());
    for (int frame = 0; frame < 3; ++frame)
    {
      refFilter.execute();
      REQUIRE(device.getError() == Error::None);
      refOutput->toHost();

      filter.executeAsync(app.commandBuffer);
      REQUIRE(device.getError() == Error::None);
      app.executeAndWait();

      outputBuffer.read(0, output.size(), output.data());
      REQUIRE(device.getError() == Error::None);
      REQUIRE(memcmp(output.data(), refOutput->getHostData(), output.size()) == 0);
    }

    device.sync();
    REQUIRE(device.getError() == Error::None);
  }

  SECTION("invalid command buffer")
  {
    filter.executeAsync(static_cast<VkCommandBuffer>(nullptr));
    REQUIRE(device.getError() == Error::InvalidArgument);
  }

  SECTION("null filter")
  {
    oidnExecuteVulkanFilterAsync(nullptr, app.commandBuffer);
    REQUIRE(getError() == Error::InvalidArgument);
  }

  SECTION("invalid shared buffers")
  {
    device.newVulkanBuffer(nullptr, 16);
    REQUIRE(device.getError() == Error::InvalidArgument);

    device.newVulkanBuffer(outputVulkanBuffer, size_t(1) << 40);
    REQUIRE(device.getError() == Error::InvalidArgument);

    char data[16];
    device.newBuffer(data, sizeof(data));
    REQUIRE(device.getError() == Error::InvalidArgument);
  }
}

#endif // defined(OIDN_DEVICE_VULKAN)

#endif // defined(OIDN_FILTER_RT)

int main(int argc, char* argv[])
{
  Catch::Session session;

  std::string deviceStr = "default";

  using namespace Catch::clara;
  auto cli
    = session.cli()
    | Opt(deviceStr, "[0-9]+|default|cpu|sycl|cuda|hip|metal|d3d12|vulkan")
        ["--device"]
        ("Open Image Denoise device to use");

  session.cli(cli);

  int returnCode = session.applyCommandLine(argc, argv);
  if (returnCode != 0)
    return returnCode;

  try
  {
    if (isdigit(deviceStr[0]))
      physicalDevice = fromString<int>(deviceStr);
    else
      deviceType = fromString<DeviceType>(deviceStr);
  }
  catch (const std::exception& e)
  {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }

  return session.run();
}
