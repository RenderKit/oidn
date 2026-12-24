// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "common/common.h"
#include "common/timer.h"
#include "utils/arg_parser.h"
#include "utils/image_io.h"
#include "utils/device_info.h"
#if defined(OIDN_TEXTURE)
  #include "utils/texture_context.h"
#endif
#include "nlohmann/json.hpp"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <map>
#include <cassert>
#include <limits>
#include <cmath>
#include <optional>
#include <cstdio>
#include <cctype>
#include <signal.h>
#ifdef VTUNE
#include <ittnotify.h>
#endif

OIDN_NAMESPACE_USING

void printUsage()
{
  std::cout << "Intel(R) Open Image Denoise" << std::endl;
  std::cout << "usage: oidnDenoise [-d/--device [0-9]+|default|cpu|sycl|cuda|hip|metal|d3d12|vulkan]" << std::endl
            << "                   [-f/--filter RTViewportSpatialDenoise|RTViewportTemporalDenoiseUpscale|RTLightmapDenoise]" << std::endl
            << "                   [--col color.pfm] [--dir directional.pfm]" << std::endl
            << "                   [--alb albedo.pfm] [--dalb diffuse_albedo.pfm] [--salb specular_albedo.pfm] [--nrm normal.pfm] [--clean_aux]" << std::endl
            << "                   [--rgh roughness.pfm] [--z linear_depth.pfm | --hwz hw_depth.pfm] [--mvb motion_back.pfm]" << std::endl
            << "                   (dalb/salb/rgh/z/hwz/mvb are temporal; hwz is hardware depth)" << std::endl
            << "                   [--inverted_depth 0|1] (hwz: reverse-Z hardware depth or not)" << std::endl
            << "                   [-E/--exposure value] (color only; default: autoexposure)" << std::endl
            << "                   [-u/--upscale factor] (temporal: output resolution = input * factor)" << std::endl
            << "                   [-j/--json frame.json] (temporal: per-frame jitterOffset, motionScale," << std::endl
            << "                    cameraNear/cameraFar)" << std::endl
            << "                   (any input/output filename may contain an FFmpeg-style frame placeholder," << std::endl
            << "                    e.g. %04d, to denoise a sequence with a single reused filter object)" << std::endl
            << "                   [-sf/--start-frame n] [-nf/--num-frames n] (sequence frame range)" << std::endl
            << "                   [--reset-at n] (temporal: reset the history at frame n, e.g. a scene cut)" << std::endl
            << "                   [-o/--output output.pfm]" << std::endl
            << "                   [-r/--ref reference_output.pfm] [--maxerror e]" << std::endl
            << "                   [-t/--type (f|float|h|half)[1|2|3|4][a], e.g. f3a, f4, h1, float3a, half2" << std::endl
            << "                      (a channel count, if given, must match the input image)]" << std::endl
            << "                   [-w/--weights weights.tza]" << std::endl
            << "                   [--threads n] [--affinity 0|1] [--inplace]" << std::endl
            << "                   [--buffer host|device|managed]" << std::endl
#if defined(OIDN_TEXTURE)
            << "                   [--texture] (pass the images in D3D12, Vulkan or SYCL shared textures)" << std::endl
#endif
            << "                   [-n times_to_run] [-v/--verbose 0-3]" << std::endl
            << "                   [--ld|--list_devices] [-h/--help]" << std::endl;
}

// Returns a number of the JSON metadata, where non-finite values are stored as strings (e.g. "NaN")
float getJsonFloat(const nlohmann::json& value)
{
  return value.is_string() ? std::stof(value.get<std::string>()) : value.get<float>();
}

void errorCallback(void* userPtr, Error error, const char* message)
{
  throw std::runtime_error(message);
}

volatile bool isCancelled = false;

void signalHandler(int signal)
{
  isCancelled = true;
}

bool progressCallback(void* userPtr, double n)
{
  std::cout << "\rDenoising " << int(n * 100.) << "% " << std::flush;
  return !isCancelled;
}

std::vector<char> loadFile(const std::string& filename)
{
  std::ifstream file(filename, std::ios::binary);
  if (file.fail())
    throw std::runtime_error("cannot open file: '" + filename + "'");
  file.seekg(0, file.end);
  const size_t size = file.tellg();
  file.seekg(0, file.beg);
  std::vector<char> buffer(size);
  file.read(buffer.data(), size);
  if (file.fail())
    throw std::runtime_error("error reading from file: '" + filename + "'");
  return buffer;
}

// --- Image sequence support (FFmpeg-style frame index placeholders) -------------------------------

// Returns true if the filename contains an FFmpeg-style frame index placeholder (%d, %03d, ...),
// which marks it as part of an image sequence. "%%" is a literal percent and is ignored.
bool hasFramePattern(const std::string& s)
{
  for (size_t i = 0; i + 1 < s.size(); ++i)
  {
    if (s[i] != '%')
      continue;
    if (s[i + 1] == '%') { ++i; continue; } // literal '%'
    size_t j = i + 1;
    while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) ++j;
    if (j < s.size() && s[j] == 'd')
      return true;
  }
  return false;
}

// Expands an FFmpeg-style frame placeholder (%d, %03d, ...) for the given frame index; the numeric
// field is the zero-padding width. "%%" becomes a literal '%'. A filename without a placeholder is
// returned unchanged, so static inputs work within a sequence.
std::string expandFramePattern(const std::string& pattern, int frame)
{
  std::string out;
  for (size_t i = 0; i < pattern.size(); )
  {
    if (pattern[i] == '%' && i + 1 < pattern.size())
    {
      if (pattern[i + 1] == '%') { out += '%'; i += 2; continue; }
      size_t j = i + 1;
      while (j < pattern.size() && std::isdigit(static_cast<unsigned char>(pattern[j]))) ++j;
      if (j < pattern.size() && pattern[j] == 'd')
      {
        // Zero-pad width, parsed manually and capped so snprintf can never overflow/truncate buf.
        int width = 0;
        for (size_t k = i + 1; k < j; ++k)
        {
          width = width * 10 + (pattern[k] - '0');
          if (width > 24) { width = 24; break; }
        }
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%0*d", width, frame);
        out += buf;
        i = j + 1;
        continue;
      }
    }
    out += pattern[i++];
  }
  return out;
}

// Returns true if the file exists and is readable.
bool fileExists(const std::string& path)
{
  return !path.empty() && std::ifstream(path).good();
}

int main(int argc, char* argv[])
{
  DeviceType deviceType = DeviceType::Default;
  PhysicalDeviceRef physicalDevice;
  std::string filterType = "RTViewportSpatialDenoise";
  std::string colorFilename, albedoFilename, normalFilename;
  std::string specularAlbedoFilename, roughnessFilename, depthFilename, motionBackFilename; // temporal AOVs
  bool albedoIsDiffuse = false; // --dalb provides diffuse albedo (set as "diffuseAlbedo", not plain "albedo")
  bool hwDepth = false;         // --hwz provides hardware depth
  std::string outputFilename, refFilename;
  std::string jsonFilename; // temporal: per-frame metadata (jitterOffset, motionScale, cameraNear/cameraFar)
  std::string weightsFilename;
  int startFrame = 0;  // first frame index of a sequence (filenames with a %d placeholder)
  int numFrames  = -1; // number of frames to process; -1 = auto (until the main input is missing)
  int resetHistoryFrame = -1; // frame index at which to reset the temporal history (-1 = never)
  //Quality quality = Quality::Default;
  Storage bufferStorage = Storage::Undefined;
  bool directional = false;
  std::optional<float> exposure;
  std::optional<bool> invertedDepth; // --inverted_depth: the hardware depth is inverted (reverse-Z)
  float upscale = 1.0f; // output resolution = input resolution * upscale (temporal upscaling)
  bool cleanAux = false;
  DataType dataType = DataType::Undefined;
  bool alignedFormat = false;
  int formatChannels = 0; // channel count requested via -t (0 = take it from the input file)
  int numRuns = 1;
  int numThreads = -1;
  int setAffinity = -1;
  //int maxMemoryMB = -1;
  bool inplace = false;
#if defined(OIDN_TEXTURE)
  bool useTextures = false; // pass the images in textures
  std::unique_ptr<TextureContext> textureContext; // outlives the device using it
#endif
  double errorThreshold = -1;
  int verbose = -1;

  // Parse the arguments
  if (argc == 1)
  {
    printUsage();
    return 1;
  }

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
      else if (opt == "f" || opt == "filter")
        filterType = args.getNextValue();
      else if (opt == "col" || opt == "hdr" || opt == "ldr")
        colorFilename = args.getNextValue();
      else if (opt == "dir")
      {
        colorFilename = args.getNextValue();
        directional = true;
      }
      else if (opt == "alb" || opt == "albedo")
        albedoFilename = args.getNextValue();
      else if (opt == "dalb") // diffuse albedo -> set as "diffuseAlbedo" (not plain "albedo")
      {
        albedoFilename = args.getNextValue();
        albedoIsDiffuse = true;
      }
      else if (opt == "salb")
        specularAlbedoFilename = args.getNextValue();
      else if (opt == "nrm" || opt == "normal")
        normalFilename = args.getNextValue();
      else if (opt == "rgh")
        roughnessFilename = args.getNextValue();
      else if (opt == "z")
      {
        depthFilename = args.getNextValue();
        hwDepth = false;
      }
      else if (opt == "hwz")
      {
        depthFilename = args.getNextValue();
        hwDepth = true;
      }
      else if (opt == "mvb")
        motionBackFilename = args.getNextValue();
      else if (opt == "o" || opt == "out" || opt == "output")
        outputFilename = args.getNextValue();
      else if (opt == "r" || opt == "ref" || opt == "reference")
        refFilename = args.getNextValue();
      else if (opt == "u" || opt == "upscale")
        upscale = args.getNextValue<float>();
      else if (opt == "j" || opt == "json")
        jsonFilename = args.getNextValue();
      else if (opt == "sf" || opt == "start_frame" || opt == "start-frame" || opt == "startFrame")
        startFrame = args.getNextValue<int>();
      else if (opt == "nf" || opt == "num_frames" || opt == "num-frames" || opt == "numFrames")
      {
        numFrames = args.getNextValue<int>();
        if (numFrames < 1)
          throw std::runtime_error("invalid number of frames");
      }
      else if (opt == "reset-at" || opt == "reset_at" || opt == "resetAt")
        resetHistoryFrame = args.getNextValue<int>();
      else if (opt == "E" || opt == "exposure")
        exposure = args.getNextValue<float>();
      else if (opt == "clean_aux" || opt == "clean-aux" || opt == "cleanAux" || opt == "cleanaux")
        cleanAux = true;
      else if (opt == "inverted_depth" || opt == "inverted-depth" || opt == "invertedDepth")
        invertedDepth = args.getNextValue<int>() != 0;
      else if (opt == "t" || opt == "type")
      {
        const FormatSpec spec = parseFormatSpec(args.getNextValue());
        dataType = spec.dataType;
        // The channel count here is determined by the input file, so a mnemonic may only restate
        // it; a mismatch is rejected once the images are loaded (see checkFormatChannels below).
        formatChannels = spec.numChannels;
        alignedFormat  = (spec.numChannels == 3) ? spec.aligned : (spec.numChannels == 0);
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
      else if (opt == "w" || opt == "weights")
        weightsFilename = args.getNextValue();
      else if (opt == "n")
        numRuns = std::max(args.getNextValue<int>(), 1);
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
        else if (val == "device")
          bufferStorage = Storage::Device;
        else if (val == "managed")
          bufferStorage = Storage::Managed;
        else
          throw std::runtime_error("invalid storage mode");
      }
#if defined(OIDN_TEXTURE)
      else if (opt == "texture")
        useTextures = true;
#endif
      else if (opt == "maxerror" || opt == "maxError" || opt == "max_error" || opt == "maxerr")
        errorThreshold = args.getNextValue<double>();
      else if (opt == "v" || opt == "verbose")
        verbose = args.getNextValue<int>();
      else if (opt == "ld" || opt == "list_devices" || opt == "list-devices" || opt == "listDevices" || opt == "listdevices")
        return printPhysicalDevices();
      else if (opt == "h" || opt == "help")
      {
        printUsage();
        return 1;
      }
      else
        throw std::invalid_argument("invalid argument '" + opt + "'");
    }

  #if defined(OIDN_ARCH_X64)
    // Set MXCSR flags
    if (!refFilename.empty())
    {
      // In reference mode we have to disable the FTZ and DAZ flags to get accurate results
      _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_OFF);
      _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_OFF);
    }
    else
    {
      // Enable the FTZ and DAZ flags to maximize performance
      _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
      _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
    }
  #endif

    // Initialize the denoising device
    std::cout << "Initializing device" << std::endl;
    Timer timer;

    DeviceRef device;
  #if defined(OIDN_TEXTURE)
    if (useTextures)
    {
      if (physicalDevice)
        throw std::runtime_error("textures require a device type (d3d12, vulkan or sycl)");
      textureContext = newTextureContext(deviceType);
      device = textureContext->newDevice();
      inplace = false; // a texture cannot be both an input and the output
    }
    else
  #endif
    if (physicalDevice)
      device = physicalDevice.newDevice();
    else
      device = newDevice(deviceType);

    const char* errorMessage;
    if (device.getError(errorMessage) != Error::None)
      throw std::runtime_error(errorMessage);
    device.setErrorFunction(errorCallback);

    if (numThreads > 0)
      device.set("numThreads", numThreads);
    if (setAffinity >= 0)
      device.set("setAffinity", bool(setAffinity));
    if (verbose >= 0)
      device.set("verbose", verbose);
    device.commit();

    const double deviceInitTime = timer.query();

    deviceType = device.get<DeviceType>("type");
    const int versionMajor = device.get<int>("versionMajor");
    const int versionMinor = device.get<int>("versionMinor");
    const int versionPatch = device.get<int>("versionPatch");

    std::cout << "  device=" << deviceType
              << ", version=" << versionMajor << "." << versionMinor << "." << versionPatch
              << ", msec=" << (1000. * deviceInitTime) << std::endl;

    // ---- Image sequence handling ---------------------------------------------------------------
    // A filename containing an FFmpeg-style frame placeholder (e.g. %04d) denotes a sequence. The
    // same filter object is then reused for every frame so temporal filters retain their internal
    // cross-frame state -- the per-frame jitter/camera updates below do not trigger a graph rebuild.
    const bool sequence =
      hasFramePattern(colorFilename)          || hasFramePattern(albedoFilename)  ||
      hasFramePattern(specularAlbedoFilename) || hasFramePattern(normalFilename)  ||
      hasFramePattern(roughnessFilename)      || hasFramePattern(depthFilename)   ||
      hasFramePattern(motionBackFilename)     || hasFramePattern(jsonFilename)    ||
      hasFramePattern(outputFilename)         || hasFramePattern(refFilename);

    if (sequence)
    {
      inplace = false; // the filter reads its inputs while writing the (separate) output
      if (!outputFilename.empty() && !hasFramePattern(outputFilename))
        std::cout << "Warning: the output filename has no frame placeholder; frames overwrite each other"
                  << std::endl;
    }

    // Filename used to probe the sequence length when --num-frames is not given.
    const std::string mainInputFilename =
      !colorFilename.empty()  ? colorFilename  :
      !normalFilename.empty() ? normalFilename : albedoFilename;
    if (sequence && numFrames < 0 && !hasFramePattern(mainInputFilename))
      throw std::runtime_error("specify --num-frames for a sequence whose main input has no frame placeholder");

    // Load the filter weights if specified (static across all frames).
    std::vector<char> weights;
    if (!weightsFilename.empty())
    {
      std::cout << "Loading filter weights" << std::endl;
      weights = loadFile(weightsFilename);
    }

    // ---- Create the filter once and set the static (non-per-frame) parameters ------------------
    std::cout << "Initializing filter" << std::endl;
    FilterRef filter = device.newFilter(filterType.c_str());

    if (filterType == "RTLightmapDenoise" && directional)
      filter.set("directional", true);

    if (exposure)
      filter.set("exposure", *exposure);
    if (cleanAux)
      filter.set("cleanAux", cleanAux);
    if (hwDepth)
      filter.set("hwDepth", hwDepth);
    if (invertedDepth)
      filter.set("invertedDepth", *invertedDepth);
    // The quality modes and the memory usage limit are not implemented at the moment
    //if (quality != Quality::Default)
    //  filter.set("quality", quality);
    //if (maxMemoryMB >= 0)
    //  filter.set("maxMemoryMB", maxMemoryMB);
    if (!weights.empty())
      filter.setData("weights", weights.data(), weights.size());

    // Progress monitors are not supported by D3D12 and Vulkan devices
    const bool showProgress = verbose <= 1 && deviceType != DeviceType::D3D12 && deviceType != DeviceType::Vulkan;
    if (showProgress)
    {
      filter.setProgressMonitorFunction(progressCallback);
      signal(SIGINT, signalHandler);
    }

    // ---- State persisting across frames --------------------------------------------------------
    std::shared_ptr<ImageBuffer> output, inputCopy;
    int outputWidth = 0, outputHeight = 0, inputChannels = 0;
    uint32_t prevHash = 0;
    int processed = 0;

  #if defined(OIDN_TEXTURE)
    // Texture mode: one texture per image parameter, reused across frames
    std::map<std::string, std::shared_ptr<TextureContext::Texture>> textures;
    auto setTexture = [&](const char* name, const ImageBuffer& image, bool isOutput)
    {
      auto& texture = textures[name];
      if (!texture)
      {
        texture = textureContext->newTexture(image, isOutput);
        filter.setImage(name, textureContext->shareTexture(device, *texture, int(image.getC())));
      }
      if (!isOutput)
        textureContext->write(*texture, image);
    };
  #endif

    // ---- Frame loop (a single image is just a one-frame sequence) ------------------------------
    for (int frame = startFrame; ; ++frame)
    {
      if (!sequence)
      {
        if (frame > startFrame)
          break; // single image: exactly one frame (--start-frame/--num-frames apply only to sequences)
      }
      else if (numFrames >= 0)
      {
        if (frame >= startFrame + numFrames)
          break;
      }
      // else (sequence with auto length): the fileExists() probe below ends the loop

      // Expand the per-frame filenames (unchanged for filenames without a placeholder).
      const std::string colorFn  = expandFramePattern(colorFilename, frame);
      const std::string albedoFn = expandFramePattern(albedoFilename, frame);
      const std::string salbFn   = expandFramePattern(specularAlbedoFilename, frame);
      const std::string normalFn = expandFramePattern(normalFilename, frame);
      const std::string roughFn  = expandFramePattern(roughnessFilename, frame);
      const std::string depthFn  = expandFramePattern(depthFilename, frame);
      const std::string motionFn = expandFramePattern(motionBackFilename, frame);
      const std::string jsonFn   = expandFramePattern(jsonFilename, frame);
      const std::string outputFn = expandFramePattern(outputFilename, frame);
      const std::string refFn    = expandFramePattern(refFilename, frame);

      // Auto-detect the end of the sequence: stop when the frame's main input is missing.
      if (sequence && numFrames < 0 && !fileExists(expandFramePattern(mainInputFilename, frame)))
        break;

      if (sequence)
        std::cout << "Frame " << frame << std::endl;
      else
        std::cout << "Loading input" << std::endl;

      // Load this frame's images. A new buffer of the same size each frame changes only the buffer
      // pointer (not the dims/format), which does not mark the filter dirtyParam and so does not
      // rebuild the graph -- preserving any temporal state.
      std::shared_ptr<ImageBuffer> input, color, albedo, specularAlbedo, normal, roughness, depth, motionBack;
      auto checkFormatChannels = [&](const std::shared_ptr<ImageBuffer>& image, const char* name)
      {
        // -t may restate the input's channel count but never change it: the count comes from the file.
        if (image && formatChannels != 0 && image->getC() != formatChannels)
          throw std::runtime_error(std::string("the requested data type has ") +
                                   std::to_string(formatChannels) + " channels but the " + name +
                                   " image has " + std::to_string(image->getC()));
      };

      if (!albedoFn.empty()) { input = albedo = loadImage(device, albedoFn, false, dataType, alignedFormat, bufferStorage); albedo->toDevice(); }
      if (!salbFn.empty())   { specularAlbedo = loadImage(device, salbFn, dataType, alignedFormat, bufferStorage); specularAlbedo->toDevice(); }
      if (!normalFn.empty()) { input = normal = loadImage(device, normalFn, dataType, alignedFormat, bufferStorage); normal->toDevice(); }
      if (!colorFn.empty())  { input = color = loadImage(device, colorFn, false, dataType, alignedFormat, bufferStorage); color->toDevice(); }
      if (!roughFn.empty())  { roughness = loadImage(device, roughFn, dataType, alignedFormat, bufferStorage); roughness->toDevice(); }
      if (!depthFn.empty())  { depth = loadImage(device, depthFn, dataType, alignedFormat, bufferStorage); depth->toDevice(); }
      if (!motionFn.empty()) { motionBack = loadImage(device, motionFn, dataType, alignedFormat, bufferStorage); motionBack->toDevice(); }

      if (!input)
        throw std::runtime_error("no input image specified");

      // The image being denoised is the one whose channel count -t may restate.
      checkFormatChannels(input, "input");

      const int width  = input->getW();
      const int height = input->getH();

      // First processed frame: resolve the output geometry and allocate the (reused) output buffer.
      if (processed == 0)
      {
        outputWidth   = int(std::lround(double(width)  * upscale));
        outputHeight  = int(std::lround(double(height) * upscale));
        inputChannels = input->getC();

        std::cout << "Resolution: " << width << "x" << height;
        if (outputWidth != width || outputHeight != height)
          std::cout << " -> " << outputWidth << "x" << outputHeight << " (upscale " << upscale << "x)";
        std::cout << std::endl;

        if (outputWidth != width || outputHeight != height)
          inplace = false; // upscaling produces a higher-resolution output, which cannot be in place

        if (inplace)
          output = input;
        else
          output = std::make_shared<ImageBuffer>(device, outputWidth, outputHeight,
                                                 makeFormat(input->getDataType(), input->getC(), alignedFormat),
                                                 bufferStorage);
        if (inplace && numRuns > 1)
          inputCopy = input->clone();
      }
      else if (inplace)
      {
        output = input; // (non-sequence only; sequences force inplace = false)
      }

      // Set this frame's images.
    #if defined(OIDN_TEXTURE)
      if (useTextures)
      {
        if (color)          setTexture("color", *color, false);
        if (albedo)         setTexture(albedoIsDiffuse ? "diffuseAlbedo" : "albedo", *albedo, false);
        if (specularAlbedo) setTexture("specularAlbedo", *specularAlbedo, false);
        if (normal)         setTexture("normal", *normal, false);
        if (roughness)      setTexture("roughness", *roughness, false);
        if (depth)          setTexture("depth", *depth, false);
        if (motionBack)     setTexture("motionBack", *motionBack, false);
        setTexture("output", *output, true);
      }
      else
    #endif
      {
      if (color)          filter.setImage("color", color->getBuffer(), color->getFormat(), color->getW(), color->getH());
      if (albedo)         filter.setImage(albedoIsDiffuse ? "diffuseAlbedo" : "albedo", albedo->getBuffer(), albedo->getFormat(), albedo->getW(), albedo->getH());
      if (specularAlbedo) filter.setImage("specularAlbedo", specularAlbedo->getBuffer(), specularAlbedo->getFormat(), specularAlbedo->getW(), specularAlbedo->getH());
      if (normal)         filter.setImage("normal", normal->getBuffer(), normal->getFormat(), normal->getW(), normal->getH());
      if (roughness)      filter.setImage("roughness", roughness->getBuffer(), roughness->getFormat(), roughness->getW(), roughness->getH());
      if (depth)          filter.setImage("depth", depth->getBuffer(), depth->getFormat(), depth->getW(), depth->getH());
      if (motionBack)     filter.setImage("motionBack", motionBack->getBuffer(), motionBack->getFormat(), motionBack->getW(), motionBack->getH());
      filter.setImage("output", output->getBuffer(), output->getFormat(), output->getW(), output->getH());
      }

      // Per-frame camera metadata. jitterOffset is in low-res pixels ([-0.5, 0.5]); cameraNear/
      // cameraFar are used only with hardware depth, which requires both (null cameraFar = infinite far).
      // These only mark the filter dirty (not dirtyParam), so committing them does NOT rebuild the
      // graph or reset temporal state.
      // The exposure is ignored because in the metadata of datasets it is only for tonemapping.
      if (!jsonFn.empty())
      {
        std::ifstream jsonFile(jsonFn);
        if (!jsonFile)
          throw std::runtime_error("could not open JSON metadata file: " + jsonFn);
        nlohmann::json meta;
        jsonFile >> meta;

        if (meta.contains("jitterOffset"))
        {
          const auto& j = meta["jitterOffset"];
          filter.set("jitterOffset", getJsonFloat(j.at(0)), getJsonFloat(j.at(1)));
        }
        if (meta.contains("motionScale"))
        {
          const auto& s = meta["motionScale"];
          filter.set("motionScale", getJsonFloat(s.at(0)), getJsonFloat(s.at(1)));
        }
        if (meta.contains("cameraNear"))
          filter.set("cameraNear", getJsonFloat(meta["cameraNear"]));
        if (meta.contains("cameraFar"))
        {
          const auto& z = meta["cameraFar"];
          filter.set("cameraFar", z.is_null() ? std::numeric_limits<float>::infinity() : getJsonFloat(z));
        }
      }

      // Restart the temporal history at the requested frame (e.g. a scene cut): the frame is then
      // denoised as if it were the first frame of a fresh sequence.
      if (frame == resetHistoryFrame)
        filter.set("resetHistory", true);

      timer.reset();
      filter.commit();
      const double commitTime = timer.query();
      if (processed == 0)
        std::cout << "  filter=" << filterType << ", msec=" << (1000. * commitTime) << std::endl;

      // Load this frame's reference output (if any).
      std::shared_ptr<ImageBuffer> ref;
      if (!refFn.empty())
      {
        ref = loadImage(device, refFn, false, dataType);
        if (ref->getW() != outputWidth || ref->getH() != outputHeight || ref->getC() != inputChannels)
          throw std::runtime_error("invalid reference output image");
      }

      // Denoise. numRuns repeats a SINGLE image (timing / determinism check); a sequence advances
      // temporal state, so each of its frames is executed exactly once.
      const int runsThisFrame = sequence ? 1 : numRuns;
      for (int run = 0; run < runsThisFrame; ++run)
      {
        if (inplace && run > 0)
          input->write(0, input->getByteSize(), inputCopy->getHostData());

        if (!showProgress)
          std::cout << "Denoising" << std::endl;
        timer.reset();

        filter.execute();

        const double denoiseTime = timer.query();

        if (showProgress)
          std::cout << std::endl;
        std::cout << "  msec=" << (1000. * denoiseTime);

      #if defined(OIDN_TEXTURE)
        if (useTextures)
          textureContext->read(*textures["output"], *output);
        else
      #endif
        output->toHost();

        if (runsThisFrame > 1 || verbose >= 2)
        {
          // Compute a hash of the output
          const size_t numBytes = output->getByteSize();
          const uint8_t* outputBytes = static_cast<const uint8_t*>(output->getHostData());
          uint32_t hash = 0x811c9dc5;
          for (size_t i = 0; i < numBytes; ++i)
          {
            hash ^= outputBytes[i];
            hash *= 0x1000193;
          }
          std::cout << ", hash=" << std::hex << std::setfill('0') << std::setw(8) << hash << std::dec << std::endl;

          if (run > 0 && hash != prevHash)
          {
            // Save debug images
            std::cout << "Saving debug images" << std::endl;
            saveImage("denoise_in.pfm",  *input,  false);
            saveImage("denoise_out.pfm", *output, false);
            if (ref)
              saveImage("denoise_ref.pfm", *ref,  false);

            throw std::runtime_error("output hash mismatch (non-deterministic output)");
          }
          prevHash = hash;
        }
        else
          std::cout << std::endl;

        if (run == 0 && ref)
        {
          // Verify the output values
          std::cout << "Verifying output" << std::endl;

          if (errorThreshold < 0.)
            errorThreshold = (input == normal || directional) ? 0.05 : 0.003;
          size_t numErrors;
          double avgError;
          std::tie(numErrors, avgError) = compareImage(*output, *ref, errorThreshold);

          std::cout << "  values=" << (output->getW() * output->getH() * output->getC())
                    << ", errors=" << numErrors << ", avgerror=" << avgError << std::endl;

          if (numErrors > 0)
          {
            // Save debug images
            std::cout << "Saving debug images" << std::endl;
            saveImage("denoise_in.pfm",  *input,  false);
            saveImage("denoise_out.pfm", *output, false);
            saveImage("denoise_ref.pfm", *ref,    false);

            throw std::runtime_error("output does not match the reference");
          }
        }
      }

      // Save this frame's output.
      if (!outputFn.empty())
      {
        std::cout << "Saving output" << std::endl;
        saveImage(outputFn, *output, false);
      }

      ++processed;
    }

    if (showProgress)
    {
      filter.setProgressMonitorFunction(nullptr);
      signal(SIGINT, SIG_DFL);
    }

    if (sequence)
    {
      if (processed == 0)
        throw std::runtime_error("no frames found for the sequence (check --start-frame and the input filenames)");
      std::cout << "Processed " << processed << " frame(s)" << std::endl;
    }
  }
  catch (const std::exception& e)
  {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }

  return 0;
}
