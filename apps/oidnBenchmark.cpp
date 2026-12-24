// Copyright 2020 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "common/common.h"
#include "common/timer.h"
#include "utils/arg_parser.h"
#include "utils/image_buffer.h"
#include "utils/device_info.h"
#include "utils/random.h"
#if defined(OIDN_TEXTURE)
  #include "utils/texture_context.h"
#endif
#include <iostream>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <regex>
#include <chrono>
#include <thread>
#ifdef VTUNE
#include <ittnotify.h>
#endif

OIDN_NAMESPACE_USING

int width  = -1;
int height = -1;
float upscale = 2.f;            // -u override: the single temporal upscale factor to benchmark
bool upscaleOverridden = false; // whether -u was passed (else the temporal filter runs at 1x/2x/3x)
DataType dataType = DataType::Float16;
bool alignedFormat = true;
int formatChannels = 3; // channel count requested via -t
//Quality quality = Quality::Default;
Storage bufferStorage = Storage::Device; // maximize performance by default
bool bufferCopy = false; // include copying between host and device in the measurements
int numRuns = 0;
//int maxMemoryMB = -1;
bool inplace = false;
#if defined(OIDN_TEXTURE)
bool useTextures = false; // pass the images in textures
std::unique_ptr<TextureContext> textureContext;
#endif

void printUsage()
{
  std::cout << "Intel(R) Open Image Denoise - Benchmark" << std::endl;
  std::cout << "usage: oidnBenchmark [-d/--device [0-9]+|default|cpu|sycl|cuda|hip|metal|d3d12|vulkan]" << std::endl
            << "                     [-r/--run regex] [-n times_to_run]" << std::endl
            << "                     [-s/--size out_width out_height] [-u/--upscale factor]" << std::endl
            << "                        (--size is the OUTPUT resolution; temporal input = output/upscale;" << std::endl
            << "                         without --upscale the temporal filter is benchmarked at 1x/2x/3x)" << std::endl
            << "                     [-t/--type (f|float|h|half)[1|2|3|4][a], e.g. f3a, f4, h1, float3a, half2" << std::endl
            << "                        (without a channel count the aligned 3-channel format is used)]" << std::endl
            << "                     [--threads n] [--affinity 0|1] [--inplace]" << std::endl
            << "                     [--buffer host(copy)|device(copy)|managed(copy)]" << std::endl
#if defined(OIDN_TEXTURE)
            << "                     [--texture] (pass the images in D3D12, Vulkan or SYCL shared textures)" << std::endl
#endif
            << "                     [-v/--verbose 0-3]" << std::endl
            << "                     [--ld|--list_devices] [-l/--list] [-h/--help]" << std::endl;
}

void errorCallback(void* userPtr, Error error, const char* message)
{
  throw std::runtime_error(message);
}

// Benchmark descriptor
struct Benchmark
{
  std::string name;
  std::string filter;
  std::vector<std::string> inputs;
  int width;           // input width  (= output width  / upscale)
  int height;          // input height (= output height / upscale)
  int outWidth;        // output width
  int outHeight;       // output height
  float upscale = 1.f; // output resolution = input resolution * upscale (temporal upscaling)

  bool hasInput(const std::string& input) const
  {
    return std::find(inputs.begin(), inputs.end(), input) != inputs.end();
  }
};

// List of all benchmarks
std::vector<Benchmark> benchmarks;

// Formats an upscale factor compactly for the benchmark name (e.g. 2.f -> "2", 1.5f -> "1.5").
std::string formatUpscale(float upscale)
{
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%g", upscale);
  return std::string(buf);
}

// Adds a benchmark to the list. `outSize` is the OUTPUT resolution (what matters for performance);
// the temporal input resolution is outSize / upscale. The output is always exactly outSize, so a
// temporal Nx benchmark is directly comparable to the spatial benchmark at the same output size.
void addBenchmark(const std::string& filter, const std::vector<std::string>& inputs,
                  const std::pair<int, int>& outSize, float upscale = 1.f)
{
  Benchmark bench;
  bench.name = filter;
  /*
  bench.name += ".";
  for (size_t i = 0; i < inputs.size(); ++i)
  {
    if (i > 0) bench.name += "_";
    bench.name += inputs[i];
  }
  */
  // Name by the OUTPUT resolution; the upscaling (temporal) variant also carries its factor.
  bench.name += "." + toString(outSize.first) + "x" + toString(outSize.second);
  if (filter == "RTViewportTemporalDenoiseUpscale")
    bench.name += "." + formatUpscale(upscale) + "x";

  bench.filter    = filter;
  bench.inputs    = inputs;
  bench.outWidth  = outSize.first;
  bench.outHeight = outSize.second;
  bench.width     = std::max(int(std::lround(outSize.first  / upscale)), 1);
  bench.height    = std::max(int(std::lround(outSize.second / upscale)), 1);
  bench.upscale   = upscale;

  benchmarks.push_back(bench);
}

// numChannels defaults to the count requested via -t: that is the shape of the image being
// denoised. The AOVs pass their own fixed counts explicitly.
std::shared_ptr<ImageBuffer> newImage(DeviceRef& device, int width, int height,
                                      int numChannels = formatChannels)
{
  return std::make_shared<ImageBuffer>(device, width, height, makeFormat(dataType, numChannels, alignedFormat),
                                       bufferStorage, bufferCopy);
}

// Initializes an image with random values
void initImage(ImageBuffer& image, Random& rng, float minValue, float maxValue)
{
  for (size_t i = 0; i < image.getSize(); ++i)
    image.set(i, minValue + rng.getFloat() * (maxValue - minValue));
  image.toDevice();
}

// Initializes a 3-channel backward motion image (mx, my in pixels; z = linear depth delta) with a
// smooth, plausible camera-motion field rather than per-pixel noise. Real motion vectors are
// spatially coherent -- neighbouring pixels move almost identically -- so the warp gathers in the
// temporal kernels land on adjacent addresses (cache-friendly). Per-pixel random motion instead
// scatters every gather across the whole image, an unrealistic worst case that inflates the
// benchmark's runtime and misrepresents real workloads.
//
// The field simulates a single frame of smooth camera movement: a global translation (camera pan)
// plus an affine screen-space gradient (rotation / zoom / dolly) plus one low-frequency wobble
// (gentle parallax), all randomized per run. Everything is a low-frequency function of the pixel
// position, so the motion gradient between neighbouring pixels is tiny. (Smoothing only the motion
// suffices: the disocclusion op dilates it by the min-depth 3x3 neighbour, but a smooth field varies
// negligibly across a 3x3 window, so the dilated motion the warp consumes stays smooth even though
// the depth buffer is still random.)
void initMotionSmooth(ImageBuffer& image, Random& rng)
{
  const int W = int(image.getW());
  const int H = int(image.getH());
  constexpr float twoPi = 6.283185307f;
  auto sym = [&](float scale) { return (rng.getFloat() * 2.f - 1.f) * scale; }; // uniform [-scale, scale]

  const float baseX = sym(12.f), baseY = sym(12.f); // global per-frame translation (pixels)
  const float gXX = sym(6.f), gXY = sym(6.f);       // affine gradient across the screen (px), from
  const float gYX = sym(6.f), gYY = sym(6.f);       //   camera rotation / zoom / dolly
  const float aX = sym(2.f), aY = sym(2.f);         // low-frequency wobble amplitude (pixels)
  const float pX = rng.getFloat() * twoPi;          // wobble phases
  const float pY = rng.getFloat() * twoPi;
  const float baseZ = sym(0.5f), gZ = sym(1.f);     // smooth linear depth delta

  for (int y = 0; y < H; ++y)
  {
    const float v = float(y) / float(H) - 0.5f; // normalized centered coords in [-0.5, 0.5]
    for (int x = 0; x < W; ++x)
    {
      const float u = float(x) / float(W) - 0.5f;
      const float mvx = baseX + gXX * u + gXY * v + aX * std::sin(twoPi * (u + v) + pX);
      const float mvy = baseY + gYX * u + gYY * v + aY * std::sin(twoPi * (u - v) + pY);
      const float dz  = baseZ + gZ * (u + v);
      image.set(size_t(y), size_t(x), size_t(0), mvx);
      image.set(size_t(y), size_t(x), size_t(1), mvy);
      image.set(size_t(y), size_t(x), size_t(2), dz);
    }
  }
  image.toDevice();
}

// Runs a benchmark and returns the total runtime
double runBenchmark(DeviceRef& device, const Benchmark& bench)
{
  std::cout << bench.name << " ..." << std::flush;

  // Initialize the filter and the buffers
  FilterRef filter = device.newFilter(bench.filter.c_str());
  Random rng;

#if defined(OIDN_TEXTURE)
  std::vector<std::shared_ptr<TextureContext::Texture>> textures;
#endif
  auto setImage = [&](const char* name, const ImageBuffer& image, bool isOutput)
  {
  #if defined(OIDN_TEXTURE)
    if (textureContext)
    {
      textures.push_back(textureContext->newTexture(image, isOutput));
      if (!isOutput)
        textureContext->write(*textures.back(), image);
      filter.setImage(name, textureContext->shareTexture(device, *textures.back(), int(image.getC())));
      return;
    }
  #endif
    filter.setImage(name, image.getBuffer(), image.getFormat(), image.getW(), image.getH());
  };

  std::shared_ptr<ImageBuffer> input;

  // Albedo: either plain "albedo" (spatial) OR diffuse+specular albedo (temporal). Plain albedo is
  // mutually exclusive with the diffuse/specular pair, so they never appear in the same benchmark.
  std::shared_ptr<ImageBuffer> albedo;
  if (bench.hasInput("alb") || bench.hasInput("calb") || bench.hasInput("dalb"))
  {
    input = albedo = newImage(device, bench.width, bench.height, 3);
    initImage(*albedo, rng, 0.f, 1.f);
    setImage(bench.hasInput("dalb") ? "diffuseAlbedo" : "albedo", *albedo, false);
  }

  std::shared_ptr<ImageBuffer> specularAlbedo; // temporal (declared/plumbed; not yet used by kernels)
  if (bench.hasInput("salb"))
  {
    specularAlbedo = newImage(device, bench.width, bench.height, 3);
    initImage(*specularAlbedo, rng, 0.f, 1.f);
    setImage("specularAlbedo", *specularAlbedo, false);
  }

  std::shared_ptr<ImageBuffer> normal;
  if (bench.hasInput("nrm") || bench.hasInput("cnrm"))
  {
    input = normal = newImage(device, bench.width, bench.height, 3);
    initImage(*normal, rng, -1.f, 1.f);
    setImage("normal", *normal, false);
  }

  std::shared_ptr<ImageBuffer> color;
  if (bench.hasInput("col") || bench.hasInput("hdr") || bench.hasInput("ldr"))
  {
    input = color = newImage(device, bench.width, bench.height);
    initImage(*color, rng, 0.f, 100.f);
    setImage("color", *color, false);
  }

  if (bench.hasInput("calb") || bench.hasInput("cnrm"))
    filter.set("cleanAux", true);

  // Temporal AOVs (declared/plumbed; not yet consumed by the kernels).
  std::shared_ptr<ImageBuffer> roughness;
  if (bench.hasInput("rgh"))
  {
    roughness = newImage(device, bench.width, bench.height, 1);
    initImage(*roughness, rng, 0.f, 1.f);
    setImage("roughness", *roughness, false);
  }

  std::shared_ptr<ImageBuffer> depth;
  if (bench.hasInput("z"))
  {
    depth = newImage(device, bench.width, bench.height, 1);
    initImage(*depth, rng, 0.f, 100.f);
    setImage("depth", *depth, false);
  }

  std::shared_ptr<ImageBuffer> motionBack;
  if (bench.hasInput("mvb"))
  {
    motionBack = newImage(device, bench.width, bench.height, 3);
    initMotionSmooth(*motionBack, rng);
    setImage("motionBack", *motionBack, false);
  }

  // Output at the (possibly upscaled) resolution; upscaling produces a larger output, not in place.
  const int outWidth  = bench.outWidth;
  const int outHeight = bench.outHeight;
  std::shared_ptr<ImageBuffer> output;
  if (inplace && outWidth == bench.width && outHeight == bench.height)
    output = input;
  else
    output = newImage(device, outWidth, outHeight);
  setImage("output", *output, true);

  // Temporal per-frame camera params.
  if (bench.filter == "RTViewportTemporalDenoiseUpscale")
  {
    filter.set("jitterOffset", 0.f, 0.f);
  }

  // The quality modes and the memory usage limit are not implemented at the moment
  //if (quality != Quality::Default)
  //  filter.set("quality", quality);

  //if (maxMemoryMB >= 0)
  //  filter.set("maxMemoryMB", maxMemoryMB);

  filter.commit();

  auto executeFilterAsync = [&]()
  {
    if (bufferCopy)
    {
      input->toDeviceAsync();
      if (albedo)
        albedo->toDeviceAsync();
      if (specularAlbedo)
        specularAlbedo->toDeviceAsync();
      if (normal)
        normal->toDeviceAsync();
      if (roughness)
        roughness->toDeviceAsync();
      if (depth)
        depth->toDeviceAsync();
      if (motionBack)
        motionBack->toDeviceAsync();
    }

    filter.executeAsync();

    if (bufferCopy)
      output->toHostAsync();
  };

  // Warmup / determine number of benchmark runs
  int numBenchmarkRuns = 0;
  if (numRuns > 0)
  {
    numBenchmarkRuns = std::max(numRuns - 1, 1);
    const int numWarmupRuns = numRuns - numBenchmarkRuns;
    for (int i = 0; i < numWarmupRuns; ++i)
      executeFilterAsync();
    device.sync();
  }
  else
  {
    // First warmup run
    executeFilterAsync();
    device.sync();

    // Second warmup run, measure time
    Timer timer;
    executeFilterAsync();
    device.sync();
    double warmupTime = timer.query();

    // Benchmark for at least 0.5 seconds or 3 times
    numBenchmarkRuns = std::max(int(0.5 / warmupTime), 3);
  }

  // Benchmark loop
  Timer timer;
  Timer asyncTimer;
  double totalAsyncTime = 0;

  #ifdef VTUNE
    __itt_resume();
  #endif

  for (int i = 0; i < numBenchmarkRuns; ++i)
  {
    asyncTimer.reset();
    executeFilterAsync();
    totalAsyncTime += asyncTimer.query();
    device.sync();
  }

  #ifdef VTUNE
    __itt_pause();
  #endif

  // Print results
  const double totalTime = timer.query();
  const double avgTime = totalTime / numBenchmarkRuns;
  const double avgAsyncTime = totalAsyncTime / numBenchmarkRuns;
  std::cout << " " << avgTime * 1000 << " msec/image"
            << " (host " << avgAsyncTime * 1000 << " msec/image)"
            << std::endl;

  return totalTime;
}

// Adds all benchmarks to the list
void addAllBenchmarks()
{
  std::vector<std::pair<int, int>> sizes;

  // Filter: RTViewportSpatialDenoise + RTViewportTemporalDenoiseUpscale
  // Sizes are OUTPUT resolutions. For each output resolution the temporal variant is benchmarked at
  // several upscale factors (its input = output / upscale), all producing the same output size, so
  // the temporal Nx tests and the spatial test can be compared directly.
#if defined(OIDN_FILTER_RT)
  if (width < 0)
    sizes = {{1920, 1080}, {2560, 1440}, {3840, 2160}, {1280, 720}};
  else
    sizes = {{width, height}};

  // Temporal upscale factors: the single -u value if given, otherwise 1x / 2x / 3x by default.
  const std::vector<float> tempUpscales =
    upscaleOverridden ? std::vector<float>{upscale} : std::vector<float>{1.f, 2.f, 3.f};

  for (const auto& size : sizes)
  {
    addBenchmark("RTViewportSpatialDenoise", {"col", "alb", "nrm"}, size);
    for (float u : tempUpscales)
      addBenchmark("RTViewportTemporalDenoiseUpscale",
                   {"col", "dalb", "salb", "nrm", "rgh", "z", "mvb"}, size, u);
    /*
    addBenchmark("RTViewportSpatialDenoise", {"ldr", "alb", "nrm"}, size);
    addBenchmark("RTViewportSpatialDenoise", {"col", "calb", "cnrm"}, size);
    addBenchmark("RTViewportSpatialDenoise", {"ldr", "calb", "cnrm"}, size);
    */
  }
#endif

  // Filter: RTLightmapDenoise
#if defined(OIDN_FILTER_RTLIGHTMAP)
  if (width < 0)
    sizes = {{2048, 2048}, {4096, 4096}, {1024, 1024}};

  for (const auto& size : sizes)
  {
    addBenchmark("RTLightmapDenoise", {"col"}, size);
  }
#endif
}

int main(int argc, char* argv[])
{
  DeviceType deviceType = DeviceType::Default;
  PhysicalDeviceRef physicalDevice;
  std::string run = ".*";
  int numThreads = -1;
  int setAffinity = -1;
  int verbose = -1;

  try
  {
    ArgParser args(argc, argv);
    while (args.hasNext())
    {
      std::string opt = args.getNextOpt();
      if (opt == "d" || opt == "dev" || opt == "device")
      {
        std::string value = args.getNext();
        if (isdigit(value[0]))
          physicalDevice = fromString<int>(value);
        else
          deviceType = fromString<DeviceType>(value);
      }
      else if (opt == "r" || opt == "run")
        run = args.getNextValue();
      else if (opt == "n")
      {
        numRuns = args.getNextValue<int>();
        if (numRuns <= 0)
          throw std::runtime_error("invalid number of runs");
      }
      else if (opt == "s" || opt == "size")
      {
        width  = args.getNextValue<int>();
        height = args.getNextValue<int>();
        if (width < 1 || height < 1)
          throw std::runtime_error("invalid image size");
      }
      else if (opt == "u" || opt == "upscale")
      {
        upscale = args.getNextValue<float>();
        if (upscale < 1.f)
          throw std::runtime_error("invalid upscale factor");
        upscaleOverridden = true;
      }
      else if (opt == "t" || opt == "type")
      {
        const FormatSpec spec = parseFormatSpec(args.getNextValue());
        dataType = spec.dataType;
        // The benchmark synthesizes its own images, so a mnemonic without a channel count means
        // the aligned 3-channel format -- the shape the filters are normally driven with.
        formatChannels = (spec.numChannels != 0) ? spec.numChannels : 3;
        alignedFormat  = (spec.numChannels != 0) ? spec.aligned     : true;
      }
      /*
      else if (opt == "q" || opt == "quality")
      {
        const auto val = toLower(args.getNextValue());
        if (val == "default")
          quality = Quality::Default;
        else if (val == "h" || val == "high")
          quality = Quality::High;
        else if (val == "b" || val == "balanced")
          quality = Quality::Balanced;
        else if (val == "f" || val == "fast")
          quality = Quality::Fast;
        else
          throw std::runtime_error("invalid filter quality mode");
      }
      */
      else if (opt == "threads")
        numThreads = args.getNextValue<int>();
      else if (opt == "affinity")
        setAffinity = args.getNextValue<int>();
      //else if (opt == "maxmem" || opt == "maxMemoryMB")
      //  maxMemoryMB = args.getNextValue<int>();
      else if (opt == "inplace")
        inplace = true;
      else if (opt == "buffer")
      {
        const auto val = toLower(args.getNextValue());
        if (val == "host")
          bufferStorage = Storage::Host;
        else if (val == "hostcopy")
          std::tie(bufferStorage, bufferCopy) = std::make_pair(Storage::Host, true);
        else if (val == "device")
          bufferStorage = Storage::Device;
        else if (val == "devicecopy")
          std::tie(bufferStorage, bufferCopy) = std::make_pair(Storage::Device, true);
        else if (val == "managed")
          bufferStorage = Storage::Managed;
        else if (val == "managedcopy")
          std::tie(bufferStorage, bufferCopy) = std::make_pair(Storage::Managed, true);
        else
          throw std::runtime_error("invalid storage mode");
      }
      else if (opt == "v" || opt == "verbose")
        verbose = args.getNextValue<int>();
    #if defined(OIDN_TEXTURE)
      else if (opt == "texture")
        useTextures = true;
    #endif
      else if (opt == "l" || opt == "list")
        run = "";
      else if (opt == "ld" || opt == "list_devices" || opt == "list-devices" || opt == "listDevices" || opt == "listdevices")
        return printPhysicalDevices();
      else if (opt == "h" || opt == "help")
      {
        printUsage();
        return 1;
      }
      else
        throw std::invalid_argument("invalid argument: '" + opt + "'");
    }

    // Add the benchmarks to the list
    addAllBenchmarks();

    if (run.empty())
    {
      // List all benchmarks
      for (const auto& bench : benchmarks)
        std::cout << bench.name << std::endl;
      return 0;
    }

  #if defined(OIDN_ARCH_X64)
    // Enable the FTZ and DAZ flags to maximize performance
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
  #endif

    // Initialize the device
    DeviceRef device;
  #if defined(OIDN_TEXTURE)
    if (useTextures)
    {
      if (physicalDevice)
        throw std::runtime_error("textures require a device type (d3d12, vulkan or sycl)");
      if (inplace || bufferCopy)
        throw std::runtime_error("textures cannot be used with --inplace or buffer copies");
      textureContext = newTextureContext(deviceType);
      device = textureContext->newDevice();
    }
    else
  #endif
    if (physicalDevice)
      device = physicalDevice.newDevice();
    else
      device = newDevice(deviceType);

    if (verbose >= 0)
      device.set("verbose", verbose);

    const char* errorMessage;
    if (device.getError(errorMessage) != Error::None)
      throw std::runtime_error(errorMessage);
    device.setErrorFunction(errorCallback);

    if (numThreads > 0)
      device.set("numThreads", numThreads);
    if (setAffinity >= 0)
      device.set("setAffinity", bool(setAffinity));

    device.commit();

    if (bufferStorage == Storage::Managed && !device.get<bool>("managedMemorySupported"))
      throw std::runtime_error("managed memory is not supported by the device");

    // Run the benchmarks
    const auto runExpr = std::regex(run);
    double prevBenchTime = 0;

    for (const auto& bench : benchmarks)
    {
      if (std::regex_match(bench.name, runExpr))
      {
        // Cooldown
        if (prevBenchTime > 0)
        {
          const int sleepTime = int(std::ceil(prevBenchTime / 2.));
          std::this_thread::sleep_for(std::chrono::seconds(sleepTime));
        }

        prevBenchTime = runBenchmark(device, bench);
      }
    }
  }
  catch (const std::exception& e)
  {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }

  return 0;
}