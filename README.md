# Intel® Open Image Denoise

This is release v3.0.0-alpha of Intel Open Image Denoise. For changes
and new features see the [changelog](CHANGELOG.md). Visit
https://www.openimagedenoise.org for more information.

# Overview

Intel Open Image Denoise is an open source library of high-performance,
high-quality denoising filters for images rendered with ray tracing.
Intel Open Image Denoise is part of the [Intel® Rendering
Toolkit](https://software.intel.com/en-us/oneapi/render-kit) and is
released under the permissive [Apache 2.0
license](http://www.apache.org/licenses/LICENSE-2.0). It has been
recognized with a [Technical Achievement
Award](https://press.oscars.org/news/14-achievements-be-honored-scientific-and-technical-awardsr)
by the Academy of Motion Picture Arts and Sciences in 2025 for its
contribution to the motion picture industry.

The purpose of Intel Open Image Denoise is to provide an open,
high-quality, efficient, and easy-to-use denoising library that allows
one to significantly reduce rendering times in ray tracing based
rendering applications. It filters out the Monte Carlo noise inherent to
stochastic ray tracing methods like path tracing, reducing the amount of
necessary samples per pixel by even multiple orders of magnitude
(depending on the desired closeness to the ground truth). A simple but
flexible C/C++ API ensures that the library can be easily integrated
into most existing or new rendering solutions.

At the heart of the Intel Open Image Denoise library is a collection of
efficient deep learning based denoising filters, which were trained to
handle a wide range of samples per pixel (spp), from 1 spp to almost
fully converged. Thus it is suitable for both preview and final-frame
rendering. The filters denoise images using the noisy color (*beauty*)
buffer together with auxiliary feature buffers (e.g. albedo, normal),
which help preserve as much detail as possible. Such buffers are
supported by most renderers as arbitrary output variables (AOVs) or can
be usually implemented with little effort.

Version 3 introduces a significantly improved, kernel prediction based
denoising algorithm, which delivers major improvements in both image
quality and performance. The library provides three groups of filters:
*viewport* filters for interactive and real-time rendering, *final
frame* filters for offline rendering, and a *lightmap* filter for
denoising precomputed lightmaps.

Version 3 has not been released yet and is currently in the alpha stage.
Only the viewport filters are implemented so far; the final frame and
lightmap filters will be added during the alpha stage.

Although the library ships with a set of pre-trained filter models, it
is not mandatory to use these. To optimize a filter for a specific
renderer, sample count, content type, scene, etc., it is possible to
train the model using the included training toolkit and user-provided
image datasets.

Intel Open Image Denoise supports a wide variety of CPUs and GPUs from
different vendors, as listed below. Currently only Intel GPUs are
supported; CPU support and support for GPUs from other vendors will be
re-added before the final release.

  - Intel® 64 architecture compatible CPUs (with at least SSE4.1)

  - ARM64 (AArch64) architecture CPUs (e.g. Apple silicon CPUs)

  - Intel Xe, Xe2, Xe3, and Xe3p architecture dedicated and integrated
    GPUs with XMX (Intel® Xe Matrix Extensions) support, including
    Intel® Arc™ B-Series Graphics, Intel® Arc™ A-Series Graphics,
    Intel® Arc™ Pro Series Graphics, Intel® Data Center GPU Flex
    Series, Intel® Data Center GPU Max Series (Linux only), and Intel®
    Core™ Ultra Processors (Series 2 and newer) with Intel® Arc™
    Graphics (Xe-LPG+, Xe-HPG, Xe-HPC, Xe2-LPG, Xe2-HPG, Xe3-LPG, and
    Xe3p-XPC microarchitectures). XMX support is *required*: Intel GPUs
    without it, e.g. Xe-LP and Xe-LPG based ones, are not supported
    anymore

  - GPUs from other vendors, including NVIDIA, AMD, and Apple GPUs
    (*not* available yet; the supported architectures are still to be
    determined)

It runs on most machines ranging from laptops to workstations and
compute nodes in HPC systems. It is efficient enough to be suitable not
only for offline rendering, but, depending on the hardware used, also
for interactive or even real-time ray tracing.

Intel Open Image Denoise exploits modern instruction sets like SSE4,
AVX2, AVX-512, Intel® Advanced Matrix Extensions (Intel® AMX), and NEON
on CPUs, and Intel® Xe Matrix Extensions (Intel® XMX) on Intel GPUs.

## System Requirements

You need an Intel® 64 (with SSE4.1) architecture compatible CPU to run
Intel Open Image Denoise, and you need a 64-bit Windows or Linux
operating system as well. ARM64 architecture CPUs and macOS are not
supported yet.

For Intel GPU support, please also install the latest Intel graphics
drivers:

  - Windows: [Intel® Graphics
    Driver](https://www.intel.com/content/www/us/en/download-center/home.html)
    32.0.101.9261 or newer

  - Linux: [Intel® Graphics Compute Runtime for oneAPI Level Zero and
    OpenCL™ Driver](https://github.com/intel/compute-runtime)
    26.44.40734.8 or newer

Using older driver versions is *not* supported and Intel Open Image
Denoise might run with only limited capabilities, have suboptimal
performance or might be unstable. Also, Resizable BAR *must* be enabled
in the BIOS for Intel dedicated GPUs if running on Linux, and strongly
recommended if running on Windows.

## Support and Contact

Intel Open Image Denoise is under active development, and though we do
our best to guarantee stable release versions a certain number of bugs,
as-yet-missing features, inconsistencies, or any other issues are still
possible. Should you find any such issues please report them immediately
via the [Intel Open Image Denoise GitHub Issue
Tracker](https://github.com/OpenImageDenoise/oidn/issues) (or, if you
should happen to have a fix for it, you can also send us a pull
request); for missing features please contact us via email at
<openimagedenoise@googlegroups.com>.

Join our [mailing
list](https://groups.google.com/d/forum/openimagedenoise/) to receive
release announcements and major news regarding Intel Open Image Denoise.

## Citation

If you use Intel Open Image Denoise in a research publication, please
cite the project using the following BibTeX entry:

``` bibtex
@misc{OpenImageDenoise,
  author = {Attila T. {\'A}fra},
  title  = {{Intel\textsuperscript{\textregistered} Open Image Denoise 3}},
  year   = {2026},
  note   = {\url{https://www.openimagedenoise.org}}
}
```

# Compilation

The latest Intel Open Image Denoise sources are always available at the
[Intel Open Image Denoise GitHub
repository](http://github.com/OpenImageDenoise/oidn). The default
`master` branch should always point to the latest tested bugfix release.

## Prerequisites

You can clone the latest Intel Open Image Denoise sources using Git with
the [Git Large File Storage (LFS)](https://git-lfs.github.com/)
extension installed:

    git clone --recursive https://github.com/OpenImageDenoise/oidn.git

Please note that installing the Git LFS extension is *required* to
correctly clone the repository. Cloning without Git LFS will seemingly
succeed but actually some of the files will be invalid and thus
compilation will fail.

Intel Open Image Denoise currently supports 64-bit Linux and Windows
operating systems. macOS is not supported yet. Before you can build
Intel Open Image Denoise you need the following basic prerequisites:

  - [CMake](http://www.cmake.org) 3.15 or newer

  - A C++17 compiler (we recommend using a Clang-based compiler but also
    support GCC and Microsoft Visual Studio 2019 and newer)

  - Python 3

To build support for GPUs, the following additional prerequisites are
needed:

#### SYCL device for Intel GPUs:

  - oneAPI DPC++ Compiler, one of the following versions (other versions
    might work as well but have *not* been validated with Intel Open
    Image Denoise):
    
      - [oneAPI DPC++
        Compiler 7.2.0](https://github.com/intel/llvm/releases/tag/v7.2.0)
        or newer. This is the open source version of the compiler.
        [Version 7.0.0](https://github.com/intel/llvm/releases/tag/v7.0.0)
        is the bare minimum, but building with it results in no texture
        support.
      - [Intel® oneAPI DPC++/C++
        Compiler](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html)
        2026.3 or newer

  - *Optional*: Intel® Graphics Offline Compiler for OpenCL™ Code
    (OCLOC), if building with `OIDN_DEVICE_SYCL_AOT` enabled
    
      - Windows: Version [2026.2.3
        / 32.0.101.9261](https://registrationcenter-download.intel.com/akdlm/IRC_NAS/46944875-4315-4cd1-b35b-3fbfdeec0f70/intel-ocloc-2026.2.3.5_offline.exe)
        or newer as a [standalone component of Intel® oneAPI
        Toolkits](https://www.intel.com/content/www/us/en/developer/articles/tool/oneapi-standalone-components.html),
        which must be extracted and its contents added to the `PATH`.
        Also included with [Intel® oneAPI
        Toolkit](https://www.intel.com/content/www/us/en/developer/tools/oneapi/oneapi-toolkit.html)
        2026.3 or newer.
    
      - Linux: Included with [Intel® Graphics Compute Runtime for oneAPI
        Level Zero and OpenCL™
        Driver](https://github.com/intel/compute-runtime)
        [26.44.40734.8](https://github.com/intel/compute-runtime/releases/tag/26.44.40734.8)
        or newer (install at least the `intel-ocloc` package).

  - If using Intel® oneAPI DPC++/C++ Compiler:
    [CMake](http://www.cmake.org) 3.25.2 or newer

  - [Ninja](https://ninja-build.org) or Make as the CMake generator. The
    Visual Studio generator is *not* supported.

Depending on your operating system, you can install some required
dependencies using `yum` or `apt-get` on Linux, and
[`vcpkg`](https://vcpkg.io) on Windows. For the other dependencies
please download the necessary packages or installers and follow the
included instructions.

## Compiling on Linux

If you are building with SYCL support on Linux, make sure that the DPC++
compiler is properly set up. The open source oneAPI DPC++ Compiler can
be downloaded and simply extracted. However, before using the compiler,
the environment must be set up as described in the [Get Started
Guide](https://github.com/intel/llvm/blob/sycl/sycl/doc/GetStartedGuide.md).

Alternatively, if you have installed Intel® oneAPI DPC++/C++ Compiler
instead, you can set up the compiler by sourcing the `vars.sh` script in
the `env` directory of the compiler install directory, for example,

    source /opt/intel/oneapi/compiler/latest/env/vars.sh

This script will put the `icx` and `icpx` compiler executables from the
Intel® oneAPI DPC++/C++ Compiler in your `PATH`.

  - Create a build directory, and go into it using a command prompt
    
        mkdir oidn/build
        cd oidn/build
    
    (We do recommend having separate build directories for different
    configurations such as release, debug, etc.).

  - CMake will use the default compiler, which on most Linux machines is
    `gcc`, but it can be switched to `clang` by executing the following:
    
        cmake -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ ..
    
    If you are building with SYCL support, which is enabled by default,
    you must set the DPC++ compiler (`clang`/`clang++` or `icx`/`icpx`)
    as the C/C++ compiler here. Note that the compiler variables cannot
    be changed after the first `cmake` or `ccmake` run.

  - Open the CMake configuration dialog
    
        ccmake ..

  - Make sure to properly set the build mode and enable the components
    and options you need. By default only SYCL device support is built.
    Then type ’c’onfigure and ’g’enerate. When back on the command
    prompt, build the library using
    
        ninja

## Compiling on Windows

If you are building with SYCL support, make sure that the DPC++ compiler
is properly set up. The open source oneAPI DPC++ Compiler can be
downloaded and simply extracted. However, before using the compiler, the
environment must be set up as described in the [Get Started
Guide](https://github.com/intel/llvm/blob/sycl/sycl/doc/GetStartedGuide.md).

Alternatively, if you have installed Intel® oneAPI DPC++/C++ Compiler
instead, you can either open a regular “Command Prompt” and execute the
`vars.bat` script in the `env` directory of the compiler install
directory, for example

    C:\Program Files (x86)\Intel\oneAPI\compiler\latest\env\vars.bat

or simply open the installed “Intel oneAPI command prompt for Intel 64
for Visual Studio”. Either way, the `icx` compiler executable from the
Intel® oneAPI DPC++/C++ Compiler will be added to your `PATH`.

On Windows we highly recommend to use Ninja as the CMake generator
because not all devices can be built using the Visual Studio generator
(e.g. SYCL).

  - Create a build directory, and go into it using a Visual Studio
    command prompt
    
        mkdir oidn/build
        cd oidn/build
    
    (We do recommend having separate build directories for different
    configurations such as release, debug, etc.).

  - CMake will use the default compiler, which on most Windows machines
    is MSVC, but it can be switched to `clang` by executing the
    following:
    
        cmake -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ ..
    
    If you are building with SYCL support, which is enabled by default,
    you must set the DPC++ compiler (`clang`/`clang++` or `icx`) as the
    C/C++ compiler here. Note that the compiler variables cannot be
    changed after the first `cmake` or `cmake-gui` run.

  - Open the CMake GUI (`cmake-gui.exe`)
    
        cmake-gui ..

  - Make sure to properly set the build mode and enable the components
    and options you need. By default only SYCL device support is built.
    Then click on Configure and Generate. When back on the command
    prompt, build the library using
    
        ninja

## CMake Configuration

The following list describes the options that can be configured in
CMake:

  - `CMAKE_BUILD_TYPE`: Can be used to switch between Debug mode
    (Debug), Release mode (Release) (default), and Release mode with
    debug symbols (RelWithDebInfo).

  - `OIDN_STATIC_LIB`: Build Open Image Denoise as a hybrid
    static/shared library (OFF by default).

  - `OIDN_LIBRARY_NAME`: Specifies the base name of the Open Image
    Denoise library files (`OpenImageDenoise` by default).

  - `OIDN_LIBRARY_VERSIONED`: Enable versioning of the Open Image
    Denoise library files, where available (ON by default).

  - `OIDN_API_NAMESPACE`: Specifies a namespace to put all Open Image
    Denoise API symbols inside. This is also added as an outer namespace
    for the C++ wrapper API. By default no namespace is used and plain C
    symbols are exported.

  - `OIDN_DEVICE_SYCL`: Enable SYCL device support for Intel GPUs (ON by
    default).

  - `OIDN_DEVICE_SYCL_AOT`: Enable ahead-of-time (AOT) compilation for
    SYCL kernels (OFF by default). Turning this on adds dependency on
    OCLOC at build time and increases binary size but decreases
    initialization time at runtime.

  - `OIDN_FILTER_RT`: Include the trained weights of the
    `RTViewportSpatialDenoise` and `RTViewportTemporalDenoiseUpscale`
    filters in the build (ON by default). Turning this OFF significantly
    decreases the size of the library binary, while the filters remain
    functional if the weights are set by the user at runtime.

  - `OIDN_APPS`: Enable building example and test applications (ON by
    default).

  - `OIDN_APPS_OPENIMAGEIO`: Enable
    [OpenImageIO](http://openimageio.org/) 2.1 or later support in the
    example and test applications to be able to load/save PNG and other
    image file formats besides PFM, PHM, and OpenEXR (OFF by default).

  - `OIDN_INSTALL_DEPENDENCIES`: Enable installing the dependencies
    (e.g. SYCL runtime) as well (OFF by default).

  - `OIDN_DEPENDENTLOADFLAG`: Value for `DEPENDENTLOADFLAG` linker flag
    on Windows. For more information, see
    [SECURITY.md](SECURITY.md#security-considerations)

  - `OpenImageIO_ROOT`: The path to the OpenImageIO installation
    (autodetected by default).

# Documentation

The following
[documentation](https://github.com/OpenImageDenoise/oidn/blob/master/readme.pdf "Intel Open Image Denoise Documentation")
of Intel Open Image Denoise can also be found as a [pdf
document](https://github.com/OpenImageDenoise/oidn/blob/master/readme.pdf "Intel Open Image Denoise Documentation").

# Open Image Denoise API

Open Image Denoise provides a C99 API (also compatible with C++) and a
C++11 wrapper API as well. For simplicity, this document mostly refers
to the C99 version of the API.

Note that Open Image Denoise 3 is currently in the alpha stage, during
which the API is subject to change.

The API is designed in an object-oriented manner, e.g. it contains
device objects (`OIDNDevice` type), buffer objects (`OIDNBuffer` type),
and filter objects (`OIDNFilter` type). All objects are
reference-counted, and handles can be released by calling the
appropriate release function (e.g. `oidnReleaseDevice`) or retained by
incrementing the reference count (e.g. `oidnRetainDevice`).

An important aspect of objects is that setting their parameters does not
have an immediate effect (with a few exceptions). Instead, objects with
updated parameters are in an unusable state until the parameters get
explicitly committed to a given object. The commit semantic allows for
batching up multiple small changes, and specifies exactly when changes
to objects will occur.

All API calls are thread-safe, but operations that use the same device
will be serialized, so the amount of API calls from different threads
should be minimized.

## Examples

To have a quick overview of the C99 and C++11 APIs, see the following
simple example code snippets for the *viewport* filters.

### Viewport Spatial Denoising (C99 API)

``` cpp
#include <OpenImageDenoise/oidn.h>
...

// Create an Open Image Denoise device
OIDNDevice device = oidnNewDevice(OIDN_DEVICE_TYPE_DEFAULT); // CPU or GPU if available
// OIDNDevice device = oidnNewDevice(OIDN_DEVICE_TYPE_CPU);
oidnCommitDevice(device);

// Create buffers for input/output images accessible by both host (CPU) and device (CPU/GPU)
OIDNBuffer colorBuf  = oidnNewBuffer(device, width * height * 3 * sizeof(float));
OIDNBuffer albedoBuf = ...

// Create a filter for denoising a beauty (color) image using auxiliary images too
// This can be an expensive operation, so try not to create a new filter for every image!
OIDNFilter filter = oidnNewFilter(device, "RTViewportSpatialDenoise");
oidnSetFilterImage(filter, "color",  colorBuf,
                   OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0); // beauty
oidnSetFilterImage(filter, "albedo", albedoBuf,
                   OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0); // auxiliary
oidnSetFilterImage(filter, "normal", normalBuf,
                   OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0); // auxiliary
oidnSetFilterImage(filter, "output", colorBuf,
                   OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0); // denoised beauty
oidnCommitFilter(filter);

// Fill the input image buffers
float* colorPtr = (float*)oidnGetBufferData(colorBuf);
...

// Filter the beauty image
oidnExecuteFilter(filter);

// Check for errors
const char* errorMessage;
if (oidnGetDeviceError(device, &errorMessage) != OIDN_ERROR_NONE)
  printf("Error: %s\n", errorMessage);

// Cleanup
oidnReleaseBuffer(colorBuf);
...
oidnReleaseFilter(filter);
oidnReleaseDevice(device);
```

### Viewport Spatial Denoising (C++11 API)

``` cpp
#include <OpenImageDenoise/oidn.hpp>
...

// Create an Open Image Denoise device
oidn::DeviceRef device = oidn::newDevice(); // CPU or GPU if available
// oidn::DeviceRef device = oidn::newDevice(oidn::DeviceType::CPU);
device.commit();

// Create buffers for input/output images accessible by both host (CPU) and device (CPU/GPU)
oidn::BufferRef colorBuf  = device.newBuffer(width * height * 3 * sizeof(float));
oidn::BufferRef albedoBuf = ...

// Create a filter for denoising a beauty (color) image using auxiliary images too
// This can be an expensive operation, so try not to create a new filter for every image!
oidn::FilterRef filter = device.newFilter("RTViewportSpatialDenoise");
filter.setImage("color",  colorBuf,  oidn::Format::Float3, width, height); // beauty
filter.setImage("albedo", albedoBuf, oidn::Format::Float3, width, height); // auxiliary
filter.setImage("normal", normalBuf, oidn::Format::Float3, width, height); // auxiliary
filter.setImage("output", colorBuf,  oidn::Format::Float3, width, height); // denoised beauty
filter.commit();

// Fill the input image buffers
float* colorPtr = (float*)colorBuf.getData();
...

// Filter the beauty image
filter.execute();

// Check for errors
const char* errorMessage;
if (device.getError(errorMessage) != oidn::Error::None)
  std::cout << "Error: " << errorMessage << std::endl;
```

### Viewport Temporal Denoising and Upscaling (C++11 API)

The temporal filter denoises a sequence of frames and optionally
upscales the result at the same time. All of its buffers and the filter
object itself should be created once at startup and reused for every
frame, because the filter keeps the temporal history of the sequence
internally. The input images are at the render resolution, while the
output image is at the (potentially higher) display resolution; the
upscaling factor is inferred from the ratio of the two.

``` cpp
#include <OpenImageDenoise/oidn.hpp>
...

const int W = 1280, H = 720;          // render (input) resolution
const int outW = 2*W, outH = 2*H;     // display (output) resolution, 2x upscaling

// Create an Open Image Denoise device
oidn::DeviceRef device = oidn::newDevice(); // CPU or GPU if available
device.commit();

// Create persistent buffers for the input/output images. Half precision and the aligned
// 3-channel formats are recommended for the best performance; depth must be single precision
const size_t halfSize = 2; // size of a half-precision floating-point value in bytes
oidn::BufferRef color  = device.newBuffer(W * H * 4 * halfSize);      // color (HDR or LDR)
oidn::BufferRef dalb   = device.newBuffer(W * H * 4 * halfSize);      // diffuse albedo
oidn::BufferRef salb   = device.newBuffer(W * H * 4 * halfSize);      // specular albedo
oidn::BufferRef normal = device.newBuffer(W * H * 4 * halfSize);      // shading normal
oidn::BufferRef rough  = device.newBuffer(W * H * 1 * halfSize);      // roughness
oidn::BufferRef depth  = device.newBuffer(W * H * 1 * sizeof(float)); // linear depth
oidn::BufferRef motion = device.newBuffer(W * H * 4 * halfSize);      // backward 2.5D motion
oidn::BufferRef output = device.newBuffer(outW * outH * 4 * halfSize);

// Create the filter and bind the buffers once, at startup
oidn::FilterRef filter = device.newFilter("RTViewportTemporalDenoiseUpscale");
filter.setImage("color",          color,  oidn::Format::Half3Aligned, W, H);
filter.setImage("diffuseAlbedo",  dalb,   oidn::Format::Half3Aligned, W, H);
filter.setImage("specularAlbedo", salb,   oidn::Format::Half3Aligned, W, H);
filter.setImage("normal",         normal, oidn::Format::Half3Aligned, W, H);
filter.setImage("roughness",      rough,  oidn::Format::Half,         W, H);
filter.setImage("depth",          depth,  oidn::Format::Float,        W, H);
filter.setImage("motion",         motion, oidn::Format::Half3Aligned, W, H);
filter.setImage("output",         output, oidn::Format::Half3Aligned, outW, outH);
filter.commit(); // expensive, done only once

// Render and denoise every frame
for (...)
{
  // Render the frame directly into the input buffers, or upload the data with
  // color.write(...), etc.
  ...

  // Set the parameters of the current frame. Changing only these is cheap: committing the
  // filter afterwards does not rebuild it
  filter.set("jitterOffset", jitterX, jitterY); // camera sub-pixel jitter (Halton), in input pixels
  // filter.set("exposure", exposure);          // optional, computed automatically if unset
  // filter.set("resetHistory", true);          // set this at scene cuts
  filter.commit();

  // Denoise and upscale the frame into the output image
  filter.execute();

  // Present or read back the output image, which is at the display resolution
  ...
}
```

## Upgrading from Open Image Denoise 2.x

Open Image Denoise 3 replaces the general-purpose `RT` filter with
separate filters for viewport and final frame rendering, and removes API
that had been deprecated since version 2.0. In this section we summarize
the code modifications necessary for upgrading from version 2.x, and
briefly mention the new features that users might find useful. For a
full description of the changes and new functionality, please see the
rest of this document.

### Filter Types

The `RT` filter has been replaced by two groups of filters: *viewport*
filters for interactive and real-time rendering, and *final frame*
filters for offline rendering. The final frame filters are not available
yet, but will be added during the alpha stage. There are two viewport
filters:

  - `RTViewportSpatialDenoise` denoises a single frame on its own,
    without using any information from previously denoised frames. This
    is currently the closest equivalent of the `RT` filter of version
    2.x, and applications that denoise independent images should simply
    create this filter type instead.

  - `RTViewportTemporalDenoiseUpscale` denoises a *sequence* of frames,
    reusing its own previous output as a temporal history, and upscales
    the result at the same time. It requires additional input images
    (most importantly motion vectors, depth, and separate diffuse and
    specular albedos) and additional per-frame parameters that describe
    the camera. This filter is new in version 3.

Both filters are described in detail in section [Filters](#filters). The
temporal history is stored inside the filter object, so a
`RTViewportTemporalDenoiseUpscale` filter must be reused across the
frames of a sequence, and denoising unrelated images with it requires
resetting that history (see the `resetHistory` parameter).

The `RTLightmap` filter has been renamed to `RTLightmapDenoise`. It is
not available yet either, but will be added during the alpha stage as
well.

### Filter Parameters

The following filter parameters have been removed, so setting them now
raises an error:

  - `hdr`: high dynamic range (HDR) and low dynamic range (LDR) color
    images are now treated equally, so the filters do not need to know
    which one the main input image is. Applications must stop setting
    this parameter.

  - `srgb`: the sRGB input mode has been removed as well. Input images
    must be in linear color space, so applications that used to denoise
    sRGB images must convert them to linear values before filtering.

  - `inputScale`: replaced by the new `exposure` parameter, which has
    the same meaning but is applied only to color images, regardless of
    whether they are HDR or LDR. Applications that set `inputScale` for
    a color image must set `exposure` instead. If left unset, the scale
    is computed automatically, which now applies to LDR images too. The
    exposure can be also read from device memory by the filter (see
    section [Exposure](#exposure)).

The `quality` parameter is currently not supported, so setting it raises
an error. The corresponding `OIDNQuality` type and its values
(`oidn::Quality` in the C++ API) are not available either.

The `maxMemoryMB` parameter is not supported by the viewport filters, so
setting it for these filters raises an error.

The read-only `tileAlignment` and `tileOverlap` parameters, including
their deprecated names `alignment` and `overlap`, are currently not
supported either, so getting them raises an error.

Currently all input AOVs of the `RTViewportSpatialDenoise` filter
(`color`, `albedo` and `normal`) are mandatory, although some of these
were optional for the `RT` filter, and the `cleanAux` parameter must be
left disabled. Optional input AOVs and `cleanAux` will be supported
again before the final release.

The following filter parameters are new, and are supported only by the
`RTViewportTemporalDenoiseUpscale` filter:

  - `resetHistory`: discards the temporal history before the next
    execution, so that frame is denoised as the first frame of a fresh
    sequence. This should be set at scene cuts and camera teleports.

  - `cameraNear`, `cameraFar`, `jitterOffset`, `motionScale`: per-frame
    camera parameters.

  - `hwDepth`, `invertedDepth`: the `depth` image contains hardware
    depth, as stored in a depth buffer, either inverted (reverse-Z) or
    not, instead of linear depth.

Setting a parameter on a filter type that does not support it now raises
an error.

### Unsetting Parameters

The `oidnUnsetFilterImage` and `oidnUnsetFilterData` functions have been
merged into a single generic function, which unsets any parameter that
can be unset (images, opaque data, and other parameters which have no
default value, e.g. `exposure`):

``` cpp
void oidnUnsetFilterParam(OIDNFilter filter, const char* name);
```

In the C++11 wrapper API, `FilterRef::unsetImage` and
`FilterRef::unsetData` have been likewise merged into
`FilterRef::unset`.

### 2D Vector Parameters

Some of the new filter parameters (e.g. `jitterOffset`) are
two-dimensional float vectors, which can be set and queried with the new
functions

``` cpp
void oidnSetFilterFloat2(OIDNFilter filter, const char* name, float x, float y);
void oidnGetFilterFloat2(OIDNFilter filter, const char* name, float* x, float* y);
```

and, in the C++11 wrapper API, with the corresponding `FilterRef::set`
and `FilterRef::get` overloads that take two floats.

### Image Formats

Two new image formats have been added, `OIDN_FORMAT_FLOAT3_ALIGNED` and
`OIDN_FORMAT_HALF3_ALIGNED`, which store a 3-channel pixel padded to 4
channels, i.e. aligned to 16 and 8 bytes respectively. The padding
channel is ignored on input and left undefined on output. These formats
can be denoised significantly faster than the packed
`OIDN_FORMAT_FLOAT3` and `OIDN_FORMAT_HALF3` formats, so we strongly
recommend using them, especially for real-time rendering. Note that
`OIDN_FORMAT_HALF3_ALIGNED` is also the most memory-efficient of the
recommended formats.

### Stricter Parameter Validation

Setting or unsetting an unknown or type-mismatched parameter of a device
or filter now raises an error (`OIDN_ERROR_INVALID_ARGUMENT`) instead of
only printing a warning. Applications that speculatively set parameters
which may not exist in every version must either stop doing so, or
handle the error.

### Removed Deprecated Functions

The functions that were deprecated in version 2.0 have been removed. If
the application still uses any of these, it must be updated to use the
replacements listed below, which have been available since version 2.0,
except `oidnUnsetFilterParam`, which is new in version 3.

| Removed function        | Replacement            |
| :---------------------- | :--------------------- |
| `oidnSetDevice1b`       | `oidnSetDeviceBool`    |
| `oidnSetDevice1i`       | `oidnSetDeviceInt`     |
| `oidnGetDevice1b`       | `oidnGetDeviceBool`    |
| `oidnGetDevice1i`       | `oidnGetDeviceInt`     |
| `oidnSetFilter1b`       | `oidnSetFilterBool`    |
| `oidnSetFilter1i`       | `oidnSetFilterInt`     |
| `oidnSetFilter1f`       | `oidnSetFilterFloat`   |
| `oidnGetFilter1b`       | `oidnGetFilterBool`    |
| `oidnGetFilter1i`       | `oidnGetFilterInt`     |
| `oidnGetFilter1f`       | `oidnGetFilterFloat`   |
| `oidnRemoveFilterImage` | `oidnUnsetFilterParam` |
| `oidnRemoveFilterData`  | `oidnUnsetFilterParam` |

Functions removed in version 3.0 and their replacements.

In the C++11 wrapper API, `FilterRef::removeImage` and
`FilterRef::removeData` have been removed as well; use
`FilterRef::unset` instead.

### ABI Changes

`oidnSetDeviceUInt`, `oidnGetDeviceUInt` and `oidnGetPhysicalDeviceUInt`
used to be inline functions defined in the header, and are now regular
exported functions of the library. This does not require any source code
changes, but applications must be recompiled against the version 3
headers; linking version 2.x object files against the version 3 library
is not supported.

### C++17

The library now requires a C++17 compiler to build. This does not affect
applications using the C99 API, and the C++11 wrapper API remains usable
from C++11 code; only building Open Image Denoise itself requires C++17.

## Physical Devices

Systems often have multiple different types of devices supported by Open
Image Denoise (CPUs and GPUs). The application can get the list of
supported *physical devices* and select which of these to use for
denoising.

The number of supported physical devices can be queried with

``` cpp
int oidnGetNumPhysicalDevices();
```

The physical devices can be identified using IDs between 0 and
(`oidnGetNumPhysicalDevices()` \(-\) 1), and are ordered *approximately*
from fastest to slowest (e.g., ID of 0 corresponds to the likely fastest
physical device). Note that the reported number and order of physical
devices may change between application runs, so no assumptions should be
made about this list.

Parameters of these physical devices can be queried using

``` cpp
bool         oidnGetPhysicalDeviceBool  (int physicalDeviceID, const char* name);
int          oidnGetPhysicalDeviceInt   (int physicalDeviceID, const char* name);
unsigned int oidnGetPhysicalDeviceUInt  (int physicalDeviceID, const char* name);
const char*  oidnGetPhysicalDeviceString(int physicalDeviceID, const char* name);
const void*  oidnGetPhysicalDeviceData  (int physicalDeviceID, const char* name,
                                         size_t* byteSize);
```

where `name` is the name of the parameter, and `byteSize` is the number
of returned bytes for data parameters. The following parameters can be
queried:

| Type     | Name                  | Description                                                                                                                         |
| :------- | :-------------------- | :---------------------------------------------------------------------------------------------------------------------------------- |
| `Int`    | `type`                | device type as an `OIDNDeviceType` value                                                                                            |
| `String` | `name`                | name string                                                                                                                         |
| `Bool`   | `uuidSupported`       | device supports universally unique identifier (UUID)                                                                                |
| `Data`   | `uuid`                | opaque UUID (`OIDN_UUID_SIZE` bytes, exists only if `uuidSupported` is `true`)                                                      |
| `Bool`   | `luidSupported`       | device supports locally unique identifier (LUID)                                                                                    |
| `Data`   | `luid`                | opaque LUID (`OIDN_LUID_SIZE` bytes, exists only if `luidSupported` is `true`)                                                      |
| `UInt`   | `nodeMask`            | bitfield identifying the node within a linked device adapter corresponding to the device (exists only if `luidSupported` is `true`) |
| `Bool`   | `pciAddressSupported` | device supports PCI address                                                                                                         |
| `Int`    | `pciDomain`           | PCI domain (exists only if `pciAddressSupported` is `true`)                                                                         |
| `Int`    | `pciBus`              | PCI bus (exists only if `pciAddressSupported` is `true`)                                                                            |
| `Int`    | `pciDevice`           | PCI device (exists only if `pciAddressSupported` is `true`)                                                                         |
| `Int`    | `pciFunction`         | PCI function (exists only if `pciAddressSupported` is `true`)                                                                       |

Constant parameters supported by physical devices.

It is also possible to directly query whether a physical device of a
particular type is supported, without iterating over all supported
physical devices:

``` cpp
bool oidnIsCPUDeviceSupported();
bool oidnIsSYCLDeviceSupported(const sycl::device* device);
bool oidnIsCUDADeviceSupported(int deviceID);
bool oidnIsHIPDeviceSupported(int deviceID);
bool oidnIsMetalDeviceSupported(MTLDevice_id device);
bool oidnIsD3D12DeviceSupported(ID3D12Device* device);
bool oidnIsVulkanDeviceSupported(VkInstance instance, VkPhysicalDevice physicalDevice);
```

## Devices

Open Image Denoise has a *logical* device concept as well, or simply
referred to as *device*, which allows different components of the
application to use the Open Image Denoise API without interfering with
each other. Each physical device may be associated with one or more
logical devices. A basic way to create a device is by calling

``` cpp
OIDNDevice oidnNewDevice(OIDNDeviceType type);
```

where the `type` enumeration maps to a specific device implementation,
which can be one of the following:

| Name                       | Description                                                          |
| :------------------------- | :------------------------------------------------------------------- |
| `OIDN_DEVICE_TYPE_DEFAULT` | select the likely fastest device (same as physical device with ID 0) |
| `OIDN_DEVICE_TYPE_CPU`     | CPU device                                                           |
| `OIDN_DEVICE_TYPE_SYCL`    | SYCL device (requires a supported Intel GPU)                         |
| `OIDN_DEVICE_TYPE_CUDA`    | CUDA device (requires a supported NVIDIA GPU)                        |
| `OIDN_DEVICE_TYPE_HIP`     | HIP device (requires a supported AMD GPU)                            |
| `OIDN_DEVICE_TYPE_METAL`   | Metal device (requires a supported Apple GPU)                        |
| `OIDN_DEVICE_TYPE_D3D12`   | Direct3D 12 device (requires a supported GPU)                        |
| `OIDN_DEVICE_TYPE_VULKAN`  | Vulkan device (requires a supported GPU)                             |

Supported device types, i.e., valid constants of type `OIDNDeviceType`.

Currently only SYCL devices are supported; creating a device of another
type raises an error.

If there are multiple supported devices of the specified type, an
implementation-dependent default will be selected.

A device can be created by specifying a physical device ID as well using

``` cpp
OIDNDevice oidnNewDeviceByID(int physicalDeviceID);
```

Applications can manually iterate over the list of physical devices and
select from them based on their properties but there are also some
built-in helper functions as well, which make creating a device by a
particular physical device property easier:

``` cpp
OIDNDevice oidnNewDeviceByUUID(const void* uuid);
OIDNDevice oidnNewDeviceByLUID(const void* luid);
OIDNDevice oidnNewDeviceByPCIAddress(int pciDomain, int pciBus, int pciDevice,
                                     int pciFunction);
```

These functions are particularly useful when the application needs
interoperability with a graphics API (e.g. Direct3D 12, Vulkan).
However, not all of these properties may be supported by the intended
physical device (or drivers might even report inconsistent identifiers),
so it is recommended to select by more than one property, if possible.

If the application requires interoperability with a particular compute
or graphics API (SYCL, CUDA, HIP, Metal, Direct3D 12, Vulkan), it is
recommended to use one of the following dedicated functions instead:

``` cpp
OIDNDevice oidnNewSYCLDevice(const sycl::queue* queues, int numQueues);
OIDNDevice oidnNewCUDADevice(const int* deviceIDs, const cudaStream_t* streams,
                             int numPairs);
OIDNDevice oidnNewHIPDevice(const int* deviceIDs, const hipStream_t* streams,
                            int numPairs);
OIDNDevice oidnNewMetalDevice(const MTLCommandQueue_id* commandQueues,
                              int numQueues);
OIDNDevice oidnNewD3D12Device(ID3D12Device* device);
OIDNDevice oidnNewVulkanDevice(VkInstance instance, VkPhysicalDevice physicalDevice,
                               VkDevice device,
                               VkQueue internalQueue, uint32_t internalQueueFamilyIndex);
```

For SYCL, it is possible to pass one or more SYCL queues which will be
used by Open Image Denoise for all device operations. This is useful
when the application wants to use the same queues for both denoising and
its own operations (e.g. rendering). Passing multiple queues is not
intended to be used for different physical devices but just for a single
SYCL root-device which consists of multiple sub-devices (e.g. Intel®
Data Center GPU Max Series having multiple Xe-Stacks/tiles). The only
supported SYCL backend is oneAPI Level Zero.

For CUDA and HIP, pairs of CUDA/HIP device IDs and corresponding streams
can be specified but the current implementation supports only one pair.
A `NULL` stream corresponds to the default stream on the corresponding
device. Open Image Denoise automatically sets and restores the current
CUDA/HIP device/context on the calling thread when necessary, thus the
current device does not have to be changed manually by the application.

For Metal, a single command queue is supported.

For Direct3D 12, the device is created from an `ID3D12Device` of the
application. Filters can be executed either on an internal command queue
or by recording them into command lists of the application (see
`oidnExecuteD3D12FilterAsync`).

For Vulkan, the device is created from a `VkDevice` of the application,
which must have been created from the specified physical device with
Vulkan 1.2 or later and the `bufferDeviceAddress` feature enabled. The
internal queue, which must belong to a queue family supporting compute,
is used only for the internal operations of the device (e.g. buffer
copies, `oidnExecuteFilter`), and the application must not access it
while it calls functions of the device. Filters can be executed either
on the internal queue or by recording them into command buffers of the
application (see `oidnExecuteVulkanFilterAsync`).

Once a device is created, you can call

``` cpp
bool         oidnGetDeviceBool(OIDNDevice device, const char* name);
void         oidnSetDeviceBool(OIDNDevice device, const char* name, bool value);
int          oidnGetDeviceInt (OIDNDevice device, const char* name);
void         oidnSetDeviceInt (OIDNDevice device, const char* name, int  value);
unsigned int oidnGetDeviceUInt(OIDNDevice device, const char* name);
void         oidnSetDeviceUInt(OIDNDevice device, const char* name, unsigned int value);
```

to set and get parameter values on the device. Note that some parameters
are constants, thus trying to set them is an error. Setting or getting a
parameter that does not exist for the device, or accessing it with a
mismatched type, is also an error (`OIDN_ERROR_INVALID_ARGUMENT`). See
the tables below for the parameters supported by devices.

| Type   | Name                     |    Default | Description                                                                                                                               |
| :----- | :----------------------- | ---------: | :---------------------------------------------------------------------------------------------------------------------------------------- |
| `Int`  | `type`                   | *constant* | device type as an `OIDNDeviceType` value                                                                                                  |
| `Int`  | `version`                | *constant* | combined version number (major.minor.patch) with two decimal digits per component                                                         |
| `Int`  | `versionMajor`           | *constant* | major version number                                                                                                                      |
| `Int`  | `versionMinor`           | *constant* | minor version number                                                                                                                      |
| `Int`  | `versionPatch`           | *constant* | patch version number                                                                                                                      |
| `Bool` | `systemMemorySupported`  | *constant* | device can directly access memory allocated with the system allocator (e.g. `malloc`)                                                     |
| `Bool` | `managedMemorySupported` | *constant* | device supports buffers created with managed storage (`OIDN_STORAGE_MANAGED`)                                                             |
| `UInt` | `externalMemoryTypes`    | *constant* | bitfield of `OIDNExternalMemoryTypeFlag` values representing the external memory types supported by the device                            |
| `UInt` | `externalSemaphoreTypes` | *constant* | bitfield of `OIDNExternalSemaphoreTypeFlag` values representing the external semaphore types supported by the device                      |
| `Bool` | `textureSupported`       | *constant* | device supports textures (`OIDNTexture`)                                                                                                  |
| `Int`  | `verbose`                |          0 | verbosity level of the console output between 0–4; when set to 0, no output is printed, when set to a higher level more output is printed |

Parameters supported by all devices.

| Type   | Name          | Default | Description                                                                                                                       |
| :----- | :------------ | ------: | :-------------------------------------------------------------------------------------------------------------------------------- |
| `Int`  | `numThreads`  |       0 | maximum number of threads which the library should use; 0 will set it automatically to get the best performance                   |
| `Bool` | `setAffinity` |  `true` | enables thread affinitization (pinning software threads to hardware threads) if it is necessary for achieving optimal performance |

Additional parameters supported only by CPU devices.

Note that the CPU device heavily relies on setting the thread affinities
to achieve optimal performance, so it is highly recommended to leave
this option enabled. However, this may interfere with the application if
that also sets the thread affinities, potentially causing performance
degradation. In such cases, the recommended solution is to either
disable setting the affinities in the application or in Open Image
Denoise, or to always set/reset the affinities before/after each
parallel region in the application (e.g., if using TBB, with
`tbb::task_arena` and `tbb::task_scheduler_observer`).

Once parameters are set on the created device, the device must be
committed with

``` cpp
void oidnCommitDevice(OIDNDevice device);
```

This device can then be used to construct further objects, such as
buffers and filters. Note that a device can be committed only once
during its lifetime.

Some functions may execute asynchronously with respect to the host. The
names of these functions are suffixed with `Async`. Asynchronous
operations are executed *in order* on the device but may not block on
the host. Eventually, it is necessary to wait for all asynchronous
operations to complete, which can be done by calling

``` cpp
void oidnSyncDevice(OIDNDevice device);
```

If any errors have occurred during asynchronous operations (e.g.,
cancellation through a progress monitor callback), those will be
reported only when synchronization is triggered explicitly with
`oidnSyncDevice` or implicitly with some other API call (e.g.,
`oidnExecuteFilter`, `oidnCommitFilter`).

Before the application exits, it should release all devices by invoking

``` cpp
void oidnReleaseDevice(OIDNDevice device);
```

Note that Open Image Denoise uses reference counting for all object
types, so this function decreases the reference count of the device, and
if the count reaches 0 the device will automatically get deleted. It is
also possible to increase the reference count by calling

``` cpp
void oidnRetainDevice(OIDNDevice device);
```

An application should typically create only a single device object per
physical device (one for *all* CPUs or one per GPU) as creation can be
very expensive and additional device objects may incur a significant
memory overhead. If required differently, it should only use a small
number of device objects at any given time.

### Error Handling

Each user thread has its own error code per device. If an error occurs
when calling an API function, this error code is set to the occurred
error if it stores no previous error. The currently stored error can be
queried by the application via

``` cpp
OIDNError oidnGetDeviceError(OIDNDevice device, const char** outMessage);
```

where `outMessage` can be a pointer to a C string which will be set to a
more descriptive error message, or it can be `NULL`. This function also
clears the error code, which assures that the returned error code is
always the first error occurred since the last invocation of
`oidnGetDeviceError` on the current thread. Note that the optionally
returned error message string is valid only until the next invocation of
the function.

Alternatively, the application can also register a callback function of
type

``` cpp
typedef void (*OIDNErrorFunction)(void* userPtr, OIDNError code, const char* message);
```

via

``` cpp
void oidnSetDeviceErrorFunction(OIDNDevice device, OIDNErrorFunction func, void* userPtr);
```

to get notified when errors occur. Only a single callback function can
be registered per device, and further invocations overwrite the
previously set callback function, which do *not* require also calling
the `oidnCommitDevice` function. Passing `NULL` as function pointer
disables the registered callback function. When the registered callback
function is invoked, it gets passed the user-defined payload (`userPtr`
argument as specified at registration time), the error code (`code`
argument) of the occurred error, as well as a string (`message`
argument) that further describes the error. The error code is always set
even if an error callback function is registered. It is recommended to
always set an error callback function, to detect all errors.

When the device construction fails, `oidnNewDevice` returns `NULL` as
device. To detect the error code of such a failed device construction,
pass `NULL` as device to the `oidnGetDeviceError` function. For all
other invocations of `oidnGetDeviceError`, a proper device handle must
be specified.

The following errors are currently used by Open Image Denoise:

| Name                              | Description                                |
| :-------------------------------- | :----------------------------------------- |
| `OIDN_ERROR_NONE`                 | no error occurred                          |
| `OIDN_ERROR_UNKNOWN`              | an unknown error occurred                  |
| `OIDN_ERROR_INVALID_ARGUMENT`     | an invalid argument was specified          |
| `OIDN_ERROR_INVALID_OPERATION`    | the operation is not allowed               |
| `OIDN_ERROR_OUT_OF_MEMORY`        | not enough memory to execute the operation |
| `OIDN_ERROR_UNSUPPORTED_HARDWARE` | the hardware (CPU/GPU) is not supported    |
| `OIDN_ERROR_CANCELLED`            | the operation was cancelled by the user    |

Possible error codes, i.e., valid constants of type `OIDNError`.

### Environment Variables

Open Image Denoise supports environment variables for overriding certain
settings at runtime, which can be useful for debugging and development:

| Name                  | Description                                                                                                                                                     |
| :-------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `OIDN_DEFAULT_DEVICE` | overrides what physical device to use with `OIDN_DEVICE_TYPE_DEFAULT`; can be `cpu`, `sycl`, `cuda`, `hip`, `metal`, `d3d12`, `vulkan`, or a physical device ID |
| `OIDN_DEVICE_CPU`     | value of 0 disables CPU device support                                                                                                                          |
| `OIDN_DEVICE_SYCL`    | value of 0 disables SYCL device support                                                                                                                         |
| `OIDN_DEVICE_CUDA`    | value of 0 disables CUDA device support                                                                                                                         |
| `OIDN_DEVICE_HIP`     | value of 0 disables HIP device support                                                                                                                          |
| `OIDN_DEVICE_METAL`   | value of 0 disables Metal device support                                                                                                                        |
| `OIDN_DEVICE_D3D12`   | value of 0 disables Direct3D 12 device support                                                                                                                  |
| `OIDN_DEVICE_VULKAN`  | value of 0 disables Vulkan device support                                                                                                                       |
| `OIDN_DEVICE_CPU_AMX` | value of 0 disables AMX support on CPU devices (e.g. for higher precision at the cost of performance)                                                           |
| `OIDN_NUM_THREADS`    | overrides `numThreads` device parameter                                                                                                                         |
| `OIDN_SET_AFFINITY`   | overrides `setAffinity` device parameter                                                                                                                        |
| `OIDN_NUM_SUBDEVICES` | overrides number of SYCL sub-devices to use (e.g. for Intel® Data Center GPU Max Series)                                                                        |
| `OIDN_VERBOSE`        | overrides `verbose` device parameter                                                                                                                            |

Environment variables supported by Open Image Denoise.

When built with the advanced `OIDN_DEBUG_TEMPORAL_CAPTURE` CMake option,
`OIDN_DEBUG_TEMPORAL_CAPTURE=N` retains N input frames per temporal
filter in system RAM and dumps them at destruction.
`OIDN_DEBUG_TEMPORAL_CAPTURE_PATH` selects the dump directory (current
working directory by default). See [temporal input
captures](doc/debug_capture.md) for the format and runtime behavior.

## Buffers

Image data can be passed to Open Image Denoise either via pointers to
memory allocated and managed by the user or by creating buffer objects.
Regardless of which method is used, the data must be allocated in a way
that it is accessible by the device (either CPU or GPU). Using buffers
is typically the preferred approach because this ensures that the
allocation requirements are fulfilled regardless of device type. To
create a new data buffer with memory allocated and owned by the device,
use

``` cpp
OIDNBuffer oidnNewBuffer(OIDNDevice device, size_t byteSize);
```

The created buffer is bound to the specified device (`device` argument).
The specified number of bytes (`byteSize`) are allocated at buffer
construction time and deallocated when the buffer is destroyed. The
memory is by default allocated as managed memory automatically migrated
between host and device, if supported, or as pinned host memory
otherwise.

If this default buffer allocation is not suitable, a buffer can be
created with a manually specified storage mode as well:

``` cpp
OIDNBuffer oidnNewBufferWithStorage(OIDNDevice device, size_t byteSize, OIDNStorage storage);
```

The supported storage modes are the following:

| Name                     | Description                                                                                                                                                               |
| :----------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `OIDN_STORAGE_UNDEFINED` | undefined storage mode                                                                                                                                                    |
| `OIDN_STORAGE_HOST`      | pinned host memory, accessible by both host and device                                                                                                                    |
| `OIDN_STORAGE_DEVICE`    | device memory, *not* accessible by the host                                                                                                                               |
| `OIDN_STORAGE_MANAGED`   | automatically migrated between host and device, accessible by both (*not* supported by all devices, `managedMemorySupported` device parameter must be checked before use) |

Supported storage modes for buffers, i.e., valid constants of type
`OIDNStorage`.

Note that the host and device storage modes are supported by all devices
but managed storage is an optional feature. Before using managed
storage, the `managedMemorySupported` device parameter should be
queried.

It is also possible to create a “shared” data buffer with memory
allocated and managed by the user with

``` cpp
OIDNBuffer oidnNewSharedBuffer(OIDNDevice device, void* devPtr, size_t byteSize);
```

where `devPtr` points to user-managed device-accessible memory and
`byteSize` is its size in bytes. At buffer construction time no buffer
data is allocated, but the buffer data provided by the user is used. The
buffer data must remain valid for as long as the buffer may be used, and
the user is responsible to free the buffer data when no longer required.
The user must also ensure that the memory is accessible to the device by
using a supported allocation function (e.g., `sycl::malloc_device`,
`cudaMalloc`, `hipMalloc`) and alignment (e.g., Metal requires the
allocation to be page-aligned).

Buffers can be also imported from graphics APIs as external memory, to
avoid expensive copying of data through host memory. Different types of
external memory can be imported from either POSIX file descriptors or
Win32 handles using

``` cpp
OIDNBuffer oidnNewSharedBufferFromFD(OIDNDevice device,
                                     OIDNExternalMemoryTypeFlags fdType,
                                     int fd, size_t byteSize);

OIDNBuffer oidnNewSharedBufferFromWin32Handle(OIDNDevice device,
                                              OIDNExternalMemoryTypeFlags handleType,
                                              void* handle, const void* name, size_t byteSize);
```

When importing from a Win32 handle, exactly one of `handle` and `name`
must be specified, where `name` is the name of the shared handle as a
null-terminated wide string.

Before exporting memory from the graphics API, the application should
find a handle type which is supported by both the Open Image Denoise
device (see the `externalMemoryTypes` device parameter) and the graphics
API. Note that different GPU vendors may support different handle types.
To ensure compatibility with all device types, applications should
support at least `OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32` on
Windows and both `OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD` and
`OIDN_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF` on Linux. All possible external
memory types are listed in the table below.

| Name                                                | Description                                                                                                                                   |
| :-------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------- |
| `OIDN_EXTERNAL_MEMORY_TYPE_FLAG_NONE`               |                                                                                                                                               |
| `OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD`          | opaque POSIX file descriptor handle (recommended on Linux)                                                                                    |
| `OIDN_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF`            | file descriptor handle for a Linux dma\_buf (recommended on Linux)                                                                            |
| `OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32`       | NT handle (recommended on Windows)                                                                                                            |
| `OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32_KMT`   | global share (KMT) handle                                                                                                                     |
| `OIDN_EXTERNAL_MEMORY_TYPE_FLAG_D3D11_TEXTURE`      | NT handle returned by `IDXGIResource1::CreateSharedHandle` referring to a Direct3D 11 texture resource                                        |
| `OIDN_EXTERNAL_MEMORY_TYPE_FLAG_D3D11_TEXTURE_KMT`  | global share (KMT) handle returned by `IDXGIResource::GetSharedHandle` referring to a Direct3D 11 texture resource                            |
| `OIDN_EXTERNAL_MEMORY_TYPE_FLAG_D3D11_RESOURCE`     | NT handle returned by `IDXGIResource1::CreateSharedHandle` referring to a Direct3D 11 resource                                                |
| `OIDN_EXTERNAL_MEMORY_TYPE_FLAG_D3D11_RESOURCE_KMT` | global share (KMT) handle returned by `IDXGIResource::GetSharedHandle` referring to a Direct3D 11 resource                                    |
| `OIDN_EXTERNAL_MEMORY_TYPE_FLAG_D3D12_HEAP`         | NT handle returned by `ID3D12Device::CreateSharedHandle` referring to a Direct3D 12 heap resource                                             |
| `OIDN_EXTERNAL_MEMORY_TYPE_FLAG_D3D12_RESOURCE`     | NT handle returned by `ID3D12Device::CreateSharedHandle` referring to a Direct3D 12 committed resource                                        |
| `OIDN_EXTERNAL_MEMORY_TYPE_FLAG_DEDICATED`          | modifier flag indicating that the external memory has dedicated allocation (used only in combination with one of the handle type flags above) |

Supported external memory type flags, i.e., valid constants of type
`OIDNExternalMemoryTypeFlag`.

Please note that if the external memory uses dedicated allocation, the
`OIDN_EXTERNAL_MEMORY_TYPE_FLAG_DEDICATED` flag must be combined with
the handle type flag (e.g., `OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32
| OIDN_EXTERNAL_MEMORY_TYPE_FLAG_DEDICATED` as `handleType`). To
maximize compatibility, we recommend to always use dedicated allocations
if possible because some backends support only dedicated allocations for
certain external memory types.

Importing external memory either transfers or retains ownership of the
provided handle depending on its kind, following the conventions of the
underlying compute and graphics APIs:

  - When importing from a POSIX file descriptor
    (`oidnNewSharedBufferFromFD`), a *successful* import transfers
    ownership of the file descriptor to Open Image Denoise. The
    application *must not* close the file descriptor, nor perform any
    other operation on it, after the import. The file descriptor is
    closed automatically when it is no longer needed (i.e., when the
    imported buffer is released). If the import fails (the function
    returns `NULL`), ownership is *not* transferred and the application
    remains responsible for closing the file descriptor.

  - When importing from a Win32 handle
    (`oidnNewSharedBufferFromWin32Handle`), ownership of the handle is
    *not* transferred to Open Image Denoise. The application retains
    ownership and must release the handle using the appropriate system
    call (e.g., `CloseHandle` for NT handle types) once it is no longer
    needed. Because NT handles hold their own reference to the
    underlying memory, the handle may be closed any time after a
    successful import. Global share (KMT) handles, however, do *not*
    hold such a reference, so the imported buffer must be released
    before the underlying memory is destroyed.

Besides synchronizing the accesses (see section
[Semaphores](#semaphores)), the application must hand external memory
exported by a graphics API over to the device whenever the device
accesses it, even on the same GPU. A Direct3D 12 resource must be in the
`D3D12_RESOURCE_STATE_COMMON` state. A Vulkan resource must be released
with a pipeline barrier whose `dstQueueFamilyIndex` is
`VK_QUEUE_FAMILY_EXTERNAL`, and the device may access it only after the
release has completed (e.g. by waiting on a shared semaphore signaled
after it). After the device has finished, the application must acquire
the resource back with a barrier whose `srcQueueFamilyIndex` is
`VK_QUEUE_FAMILY_EXTERNAL` before using it in Vulkan; otherwise its
contents are undefined. For a resource with concurrent sharing mode, the
other queue family index of these barriers is `VK_QUEUE_FAMILY_IGNORED`.

Metal buffers can be imported directly with

``` cpp
OIDNBuffer oidnNewSharedBufferFromMetal(OIDNDevice device, MTLBuffer_id buffer);
```

Note that if a buffer with an `MTLStorageModeManaged` storage mode is
imported, it is the responsibility of the user to synchronize the
contents of the buffer between the host and the device.

Direct3D 12 buffer resources can be imported directly with

``` cpp
OIDNBuffer oidnNewSharedBufferFromD3D12(OIDNDevice device, ID3D12Resource* resource);
```

The resource must be a buffer created on the same `ID3D12Device` as the
Open Image Denoise device with the
`D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS` flag. It must be in the
`D3D12_RESOURCE_STATE_UNORDERED_ACCESS` state whenever it is accessed by
Open Image Denoise. The imported buffer holds a reference to the
resource.

Vulkan buffers can be imported directly with

``` cpp
OIDNBuffer oidnNewSharedBufferFromVulkan(OIDNDevice device, VkBuffer buffer,
                                         size_t byteSize);
```

The first `byteSize` bytes of the buffer are imported. The buffer must
be created on the same `VkDevice` as the Open Image Denoise device with
the `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`,
`VK_BUFFER_USAGE_TRANSFER_SRC_BIT`, and
`VK_BUFFER_USAGE_TRANSFER_DST_BIT` usages, and it must be bound to
memory allocated with the `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT` flag.
A buffer with exclusive sharing mode must be owned by the queue family
executing the commands of the device that access it. The imported buffer
does not own the Vulkan buffer, which must remain valid until the
imported buffer is released and the device has finished using it.

Similar to device objects, buffer objects are also reference-counted and
can be retained and released by calling the following functions:

``` cpp
void oidnRetainBuffer (OIDNBuffer buffer);
void oidnReleaseBuffer(OIDNBuffer buffer);
```

The size in bytes and storage mode of the buffer can be queried using

``` cpp
size_t      oidnGetBufferSize   (OIDNBuffer buffer);
OIDNStorage oidnGetBufferStorage(OIDNBuffer buffer);
```

It is possible to get a pointer directly to the buffer data, which is
usually the preferred way to access the data stored in the buffer:

``` cpp
void* oidnGetBufferData(OIDNBuffer buffer);
```

Accessing the data on the host through this pointer is possible *only*
if the buffer was created with `OIDN_STORAGE_HOST` or
`OIDN_STORAGE_MANAGED`. Note that a `NULL` pointer may be returned if
the buffer is empty.

In some cases better performance can be achieved by using device storage
for buffers. Such data can be accessed on the host by copying to/from
host memory (including pageable system memory) using the following
functions:

``` cpp
void oidnReadBuffer(OIDNBuffer buffer,
                    size_t byteOffset, size_t byteSize, void* dstHostPtr);

void oidnWriteBuffer(OIDNBuffer buffer,
                     size_t byteOffset, size_t byteSize, const void* srcHostPtr);
```

These functions will always block until the read/write operation has
been completed, which is often suboptimal. The following functions
execute these operations asynchronously:

``` cpp
void oidnReadBufferAsync(OIDNBuffer buffer,
                         size_t byteOffset, size_t byteSize, void* dstHostPtr);

void oidnWriteBufferAsync(OIDNBuffer buffer,
                          size_t byteOffset, size_t byteSize, const void* srcHostPtr);
```

When copying asynchronously, the user must ensure correct
synchronization with the device by calling `oidnSyncDevice` before
accessing the copied data or releasing the buffer. Failure to do so will
result in undefined behavior.

### Data Format

Buffers store opaque data and thus have no information about the type
and format of the data. Other objects, e.g. filters, typically require
specifying the format of the data stored in buffers or shared via
pointers. This can be done using the `OIDNFormat` enumeration type:

| Name                         | Description                                       |
| :--------------------------- | :------------------------------------------------ |
| `OIDN_FORMAT_UNDEFINED`      | undefined format                                  |
| `OIDN_FORMAT_FLOAT`          | 32-bit floating-point scalar                      |
| `OIDN_FORMAT_FLOAT[234]`     | 32-bit floating-point \[234\]-element vector      |
| `OIDN_FORMAT_FLOAT3_ALIGNED` | 32-bit floating-point 3-element vector, padded to |
|                              | 16 bytes                                          |
| `OIDN_FORMAT_HALF`           | 16-bit floating-point scalar                      |
| `OIDN_FORMAT_HALF[234]`      | 16-bit floating-point \[234\]-element vector      |
| `OIDN_FORMAT_HALF3_ALIGNED`  | 16-bit floating-point 3-element vector, padded to |
|                              | 8 bytes                                           |

Supported data formats, i.e., valid constants of type `OIDNFormat`.

The padding of the aligned 3-element formats is ignored on input and
left undefined on output. Images in these formats can be denoised
significantly faster than in the packed 3-element formats, so we
strongly recommend using them, especially for real-time rendering.

## Textures

As an alternative to buffers, the images of filters can be stored in
textures of graphics APIs, which avoids copying them between textures
and buffers. Textures are supported only if the `textureSupported`
device parameter is `true`, which currently requires a SYCL device on
Windows. An image may be a whole texture or a rectangular region of it,
which is specified when the texture is set as an image parameter of a
filter (see section [Filters](#filters)).

Textures can be imported from external memory with

``` cpp
OIDNTexture oidnNewSharedTextureFromWin32Handle(OIDNDevice device,
                                                OIDNExternalMemoryTypeFlags handleType,
                                                void* handle, const void* name,
                                                OIDNTextureFormat format,
                                                size_t width, size_t height,
                                                int numChannels);
```

The memory must hold a single-sample 2D texture with optimal tiling and
one mip level and array layer, of the specified format and size, and
nothing else. Exactly one of `handle` and `name` must be specified. The
supported handle types are
`OIDN_EXTERNAL_MEMORY_TYPE_FLAG_D3D12_RESOURCE`, a handle returned by
`ID3D12Device::CreateSharedHandle` for a committed resource created with
the `D3D12_HEAP_FLAG_SHARED` flag, and
`OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32`, e.g. a handle exported
from Vulkan memory dedicated to an image
(`VkMemoryDedicatedAllocateInfo`). Ownership of the handle is not
transferred to the device, so the application must close it.

Filters use the first `numChannels` channels of the texture, or all of
its channels if `numChannels` is 0; e.g. an RGB color image can be
stored in the RGB channels of an RGBA texture. Writing a texture sets
its channels beyond the first `numChannels` to zero, except alpha, which
is set to one.

The format is one of the following `OIDNTextureFormat` values, whose
channels are stored in R, G, B, A order starting at the lowest address,
or the lowest bit for the packed format:

| Name                                | Description                                                    |
| :---------------------------------- | :------------------------------------------------------------- |
| `OIDN_TEXTURE_FORMAT_UNDEFINED`     | undefined format                                               |
| `OIDN_TEXTURE_FORMAT_R32_FLOAT`     | 32-bit floating-point R (similarly `RG32`, `RGBA32`)           |
| `OIDN_TEXTURE_FORMAT_R16_FLOAT`     | 16-bit floating-point R (similarly `RG16`, `RGBA16`)           |
| `OIDN_TEXTURE_FORMAT_R16_UNORM`     | 16-bit unsigned normalized R (similarly `RG16`, `RGBA16`)      |
| `OIDN_TEXTURE_FORMAT_R16_SNORM`     | 16-bit signed normalized R (similarly `RG16`, `RGBA16`)        |
| `OIDN_TEXTURE_FORMAT_R8_UNORM`      | 8-bit unsigned normalized R (similarly `RG8`, `RGBA8`)         |
| `OIDN_TEXTURE_FORMAT_R8_SNORM`      | 8-bit signed normalized R (similarly `RG8`, `RGBA8`)           |
| `OIDN_TEXTURE_FORMAT_RGB10A2_UNORM` | 32-bit packed unsigned normalized RGB (10 bits) and A (2 bits) |

Supported texture formats, i.e., valid constants of type
`OIDNTextureFormat`.

The application must synchronize the accesses of the graphics API and
the device to a texture imported from external memory (e.g. with shared
semaphores) and keep it in a layout or state accessible to both
(e.g. `D3D12_RESOURCE_STATE_COMMON`, `VK_IMAGE_LAYOUT_GENERAL`) while
commands of the device using it are executed. A Vulkan image must also
be released to and acquired back from `VK_QUEUE_FAMILY_EXTERNAL` like
other shared memory (see section [Buffers](#buffers)). Distinct textures
imported from the same memory are not detected as such, so they must not
be set as both an input and the output of a filter.

Direct3D 12 textures can be imported directly with

``` cpp
OIDNTexture oidnNewSharedTextureFromD3D12(OIDNDevice device,
                                          ID3D12Resource* resource,
                                          int numChannels);
```

The resource must be a single-sample 2D texture (not an array) created
on the same `ID3D12Device` as the Open Image Denoise device, of which
the first mip level is used. Its format must be a floating-point,
`UNORM` or `SNORM` format with R, RG, RGB or RGBA channels
(e.g. `DXGI_FORMAT_R16G16B16A16_FLOAT`, `DXGI_FORMAT_R11G11B10_FLOAT`,
`DXGI_FORMAT_R8G8B8A8_UNORM`, `DXGI_FORMAT_R32_FLOAT`). The channels are
used in the same way as those of textures imported from external memory.
Filters read input textures in the
`D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE` state and write output
textures in the `D3D12_RESOURCE_STATE_UNORDERED_ACCESS` state, which
requires the `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS` flag. The
imported texture holds a reference to the resource.

Vulkan textures can be imported directly from an image view with

``` cpp
OIDNTexture oidnNewSharedTextureFromVulkan(OIDNDevice device,
                                           VkImageView imageView, VkImage image,
                                           int format,
                                           size_t width, size_t height,
                                           int numChannels);
```

The view must be a 2D view of one mip level and array layer of `image`,
a single-sample 2D image with optimal tiling created on the same
`VkDevice` as the Open Image Denoise device. `format` is the `VkFormat`
of the view, which must be a floating-point, `UNORM` or `SNORM` format
with R, RG, RGB or RGBA channels (e.g. `VK_FORMAT_R16G16B16A16_SFLOAT`,
`VK_FORMAT_B10G11R11_UFLOAT_PACK32`, `VK_FORMAT_R8G8B8A8_UNORM`,
`VK_FORMAT_R32_SFLOAT`), and `width` and `height` are the size of the
viewed mip level. The channels are used in the same way as those of
textures imported from external memory. Filters read input textures in
the `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL` layout, which requires
the `VK_IMAGE_USAGE_SAMPLED_BIT` usage, and write output textures in the
`VK_IMAGE_LAYOUT_GENERAL` layout, which requires the
`VK_IMAGE_USAGE_STORAGE_BIT` usage. An image with exclusive sharing mode
must be owned by the queue family executing the commands of the device
that access it. The image and the view are not owned by the texture:
they must remain valid while commands of the device using the texture
are recorded or executed.

The reference counted texture objects can be retained and released with

``` cpp
void oidnRetainTexture (OIDNTexture texture);
void oidnReleaseTexture(OIDNTexture texture);
```

## Semaphores

Access to external buffers and textures imported from graphics APIs
needs to be explicitly synchronized between Open Image Denoise and
graphics operations to avoid race conditions. The most efficient way is
by using external semaphores also imported from the graphics API, which
enable synchronization on the GPU device instead of the host (but this
depends on the implementation).

External semaphores can be imported similarly to buffers:

``` cpp
OIDNSemaphore oidnNewSharedSemaphoreFromFD(OIDNDevice device,
                                           OIDNExternalSemaphoreTypeFlags fdType,
                                           int fd);

OIDNSemaphore oidnNewSharedSemaphoreFromWin32Handle(OIDNDevice device,
                                                    OIDNExternalSemaphoreTypeFlags handleType,
                                                    void* handle, const void* name);
```

When importing from a Win32 handle, exactly one of `handle` and `name`
must be specified, where `name` is the name of the shared handle as a
null-terminated wide string.

The semaphore handle types supported by Open Image Denoise can be
queried using the `externalSemaphoreTypes` device parameter. The
possible semaphore type flags are listed in the following table.

| Name                                                         | Description                                                            |
| :----------------------------------------------------------- | :--------------------------------------------------------------------- |
| `OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_NONE`                     |                                                                        |
| `OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_OPAQUE_FD`                | opaque POSIX file descriptor handle                                    |
| `OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_OPAQUE_WIN32`             | opaque NT handle                                                       |
| `OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_OPAQUE_WIN32_KMT`         | opaque global share (KMT) handle                                       |
| `OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_D3D11_FENCE`              | NT handle referencing a Direct3D 11 fence object                       |
| `OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_D3D12_FENCE`              | NT handle referencing a Direct3D 12 fence object                       |
| `OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_KEYED_MUTEX`              | NT handle referencing a Direct3D 11 keyed mutex object                 |
| `OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_KEYED_MUTEX_KMT`          | global share (KMT) handle referencing a Direct3D 11 keyed mutex object |
| `OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_TIMELINE_SEMAPHORE_FD`    | POSIX file descriptor referencing a timeline semaphore                 |
| `OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_TIMELINE_SEMAPHORE_WIN32` | NT handle referencing a timeline semaphore                             |

Supported external semaphore type flags, i.e., valid constants of type
`OIDNExternalSemaphoreTypeFlag`.

As with external buffers, importing an external semaphore transfers or
retains ownership of the provided handle depending on its kind:

  - When importing from a POSIX file descriptor
    (`oidnNewSharedSemaphoreFromFD`), a *successful* import transfers
    ownership of the file descriptor to Open Image Denoise. The
    application *must not* close the file descriptor, nor perform any
    other operation on it, after the import. The file descriptor is
    closed automatically when it is no longer needed (i.e., when the
    imported semaphore is released). If the import fails (the function
    returns `NULL`), ownership is *not* transferred and the application
    remains responsible for closing the file descriptor.

  - When importing from a Win32 handle
    (`oidnNewSharedSemaphoreFromWin32Handle`), ownership of the handle
    is *not* transferred to Open Image Denoise. The application retains
    ownership and must release the handle using the appropriate system
    call (e.g., `CloseHandle` for NT handle types) once it is no longer
    needed. Because NT handles hold their own reference to the
    underlying semaphore, the handle may be closed any time after a
    successful import. Global share (KMT) handles, however, do *not*
    hold such a reference, so the imported semaphore must be released
    before the underlying semaphore is destroyed.

The reference counted semaphore objects can be retained and released
with

``` cpp
void oidnRetainSemaphore(OIDNSemaphore semaphore);
void oidnReleaseSemaphore(OIDNSemaphore semaphore);
```

One or more semaphores can be signaled or waited on asynchronously by
calling the following functions:

``` cpp
void oidnSignalSemaphoresAsync(OIDNDevice device,
                               const OIDNSemaphore* semaphores,
                               const uint64_t* values,
                               int numSemaphores);

void oidnWaitSemaphoresAsync(OIDNDevice device,
                             const OIDNSemaphore* semaphores,
                             const uint64_t* values,
                             const uint32_t* timeoutsMs,
                             int numSemaphores);
```

The `values` and `timeoutsMs` parameters are needed only for certain
kinds of semaphores (e.g. fences, keyed mutexes), for other semaphores
these values are ignored and the pointers may be `NULL`. The meaning of
the `values` parameter depends on the respective semaphore types
(e.g. for fences it is the value to set/wait for, for keyed mutexes it
is the key).

## Filters

Filters are the main objects in Open Image Denoise that are responsible
for the actual denoising. The library ships with a collection of filters
which are optimized for different types of images and use cases. To
create a filter object, call

``` cpp
OIDNFilter oidnNewFilter(OIDNDevice device, const char* type);
```

where `type` is the name of the filter type to create. The supported
filter types are documented later in this section.

Creating filter objects can be very expensive, therefore it is
*strongly* recommended to reuse the same filter for denoising as many
images as possible, as long as these images have the same size, format,
and features (i.e., only the memory locations and pixel values may be
different). Otherwise (e.g. for images with different resolutions),
reusing the same filter would not have any benefits.

Once created, filter objects can be retained and released with

``` cpp
void oidnRetainFilter (OIDNFilter filter);
void oidnReleaseFilter(OIDNFilter filter);
```

After creating a filter, it needs to be set up by specifying the input
and output images, and potentially setting other parameter values as
well.

To set image parameters of a filter, you can use one of the following
functions:

``` cpp
void oidnSetFilterImage(OIDNFilter filter, const char* name,
                        OIDNBuffer buffer, OIDNFormat format,
                        size_t width, size_t height,
                        size_t byteOffset,
                        size_t pixelByteStride, size_t rowByteStride);

void oidnSetSharedFilterImage(OIDNFilter filter, const char* name,
                              void* devPtr, OIDNFormat format,
                              size_t width, size_t height,
                              size_t byteOffset,
                              size_t pixelByteStride, size_t rowByteStride);
```

It is possible to specify either a data buffer object (`buffer`
argument) with the `oidnSetFilterImage` function, or directly a pointer
to user-managed device-accessible data (`devPtr` argument) with the
`oidnSetSharedFilterImage` function. Regardless of whether a buffer or a
pointer is specified, the data *must* be accessible to the device. The
easiest way to guarantee this regardless of the device type (CPU or GPU)
is using buffer objects.

In both cases, you must also specify the name of the image parameter to
set (`name` argument, e.g. `"color"`, `"output"`), the pixel format
(`format` argument), the width and height of the image in number of
pixels (`width` and `height` arguments), the starting offset of the
image data (`byteOffset` argument), the pixel stride (`pixelByteStride`
argument) and the row stride (`rowByteStride` argument), in number of
bytes.

If the pixels and/or rows are stored contiguously (tightly packed
without any gaps), you can set `pixelByteStride` and/or `rowByteStride`
to 0 to let the library compute the actual strides automatically, as a
convenience.

The byte offset and the strides must be multiples of the size of a
single channel value, which is 4 bytes for `FLOAT` and 2 bytes for
`HALF` formats, and the specified pointer or the data of the buffer must
be aligned to this size as well. Otherwise an
`OIDN_ERROR_INVALID_ARGUMENT` error is raised.

The data of an image, from its first to its last pixel including the row
and pixel padding, must not exceed 4 GB. Larger images are rejected with
an `OIDN_ERROR_INVALID_ARGUMENT` error.

Images support only `FLOAT` and `HALF` pixel formats with up to 4
channels, including the aligned 3-channel formats. The alpha channel of
the `color` image can be denoised together with the other channels by
using a 4-channel format (e.g. `OIDN_FORMAT_HALF4`) for both `color` and
`output`. Custom image layouts with extra channels or other data, which
are not part of the pixel format, are supported as well by specifying a
non-zero pixel stride. This way, expensive image layout conversion and
copying can be avoided but the extra channels will be ignored by the
filter. If these channels also need to be denoised, separate filters can
be used.

The viewport filters process color images in half precision regardless
of the pixel format: input values greater than 65504 are clamped to this
value, and the output values are rounded to half precision.

Image parameters can also be set to textures with

``` cpp
void oidnSetFilterTexture(OIDNFilter filter, const char* name, OIDNTexture texture,
                          size_t x, size_t y, size_t width, size_t height);
```

The image is the rectangular region of the texture which has its
top-left pixel at the position (`x`, `y`) and the size of `width` by
`height` pixels. If `width` and/or `height` are zero, the region extends
to the right and/or bottom edge of the texture, thus passing zero for
all four arguments selects the whole texture. A region which is not
inside the texture is rejected with an `OIDN_ERROR_INVALID_ARGUMENT`
error. Regions are useful if an image occupies only a part of a texture,
e.g. the viewport of a larger render target or one view of a texture
atlas. Filters neither read nor write the texture outside the regions of
their images: the borders of a region are the borders of the image.

The image parameters of a filter must be either all textures or all
buffers and pointers; mixing them is not supported. Different input
images may be regions of the same texture, but a texture cannot be both
an input and the output of a filter, even if the regions are disjoint.

To unset a previously set image parameter, returning it to a state as if
it had not been set, call

``` cpp
void oidnUnsetFilterParam(OIDNFilter filter, const char* name);
```

This function can be also used to unset opaque data parameters, and
those of the other parameters described below that have no default value
(e.g. `exposure`). Parameters which have a default value cannot be
unset, and trying to do so raises an `OIDN_ERROR_INVALID_ARGUMENT`
error.

Some special data used by filters are opaque/untyped (e.g. trained model
weights blobs), which can be specified with the
`oidnSetSharedFilterData` function:

``` cpp
void oidnSetSharedFilterData(OIDNFilter filter, const char* name,
                             void* hostPtr, size_t byteSize);
```

This data (`hostPtr`) must be accessible to the *host*, therefore system
memory allocation is suitable (i.e., there is no reason to use buffer
objects for allocation).

Modifying the contents of an opaque data parameter after setting it as a
filter parameter is allowed but the filter needs to be notified that the
data has been updated by calling

``` cpp
void oidnUpdateFilterData(OIDNFilter filter, const char* name);
```

Filters may have parameters other than images and opaque data as well,
which you can set and get using the following functions:

``` cpp
bool  oidnGetFilterBool  (OIDNFilter filter, const char* name);
void  oidnSetFilterBool  (OIDNFilter filter, const char* name, bool  value);
int   oidnGetFilterInt   (OIDNFilter filter, const char* name);
void  oidnSetFilterInt   (OIDNFilter filter, const char* name, int   value);
float oidnGetFilterFloat (OIDNFilter filter, const char* name);
void  oidnSetFilterFloat (OIDNFilter filter, const char* name, float value);
void  oidnGetFilterFloat2(OIDNFilter filter, const char* name, float* x, float* y);
void  oidnSetFilterFloat2(OIDNFilter filter, const char* name, float  x, float  y);
```

Setting, getting, or unsetting a filter parameter of any kind that does
not exist for the filter, or accessing it with a mismatched type, raises
an `OIDN_ERROR_INVALID_ARGUMENT` error.

Filters support a progress monitor callback mechanism that can be used
to report progress of filter operations and to cancel them as well.
Calling `oidnSetFilterProgressMonitorFunction` registers a progress
monitor callback function (`func` argument) with payload (`userPtr`
argument) for the specified filter (`filter` argument):

``` cpp
typedef bool (*OIDNProgressMonitorFunction)(void* userPtr, double n);

void oidnSetFilterProgressMonitorFunction(OIDNFilter filter,
                                          OIDNProgressMonitorFunction func,
                                          void* userPtr);
```

Only a single callback function can be registered per filter, and
further invocations overwrite the previously set callback function.
Passing `NULL` as function pointer disables the registered callback
function. Once registered, Open Image Denoise will invoke the callback
function multiple times during filter operations, by passing the payload
as set at registration time (`userPtr` argument), and a `double` in the
range \[0, 1\] which estimates the progress of the operation (`n`
argument). When returning `true` from the callback function, Open Image
Denoise will continue the filter operation normally. When returning
`false`, the library will attempt to cancel the filter operation as soon
as possible, and if that is fulfilled, it will raise an
`OIDN_ERROR_CANCELLED` error. Note that cancellation is not guaranteed.

The callback function *must not* call any Open Image Denoise API
function except `oidnGetDeviceError`, otherwise a deadlock occurs.

Using a progress monitor callback function introduces some overhead,
which may be significant on GPU devices, hurting performance. Therefore
we strongly recommend progress monitoring only for offline denoising,
when denoising an image is expected to take several seconds.

After setting all necessary parameters for the filter, the changes must
be committed by calling

``` cpp
void oidnCommitFilter(OIDNFilter filter);
```

The parameters can be updated after committing the filter, but it must
be re-committed for any new changes to take effect. Committing major
changes to the filter (e.g. setting an image parameter that was not set
before, unsetting one, changing the size or the format of an image)
rebuilds the filter, which can be expensive, and thus should not be done
frequently (e.g. per frame).

Setting an image parameter again is *not* a major change if only the
location of the image changes, i.e. if the image keeps its size, format
and number of channels but is stored in another buffer or texture, at
another pointer or byte offset, with other strides, or in a region at
another position of a texture. Committing such changes is cheap, thus
the images may be set for every frame (e.g. if the renderer alternates
between render targets, or if the viewport moves in its texture), as
long as this does not change whether the output image may share its
memory with an input image.

If committing a filter fails with an `OIDN_ERROR_OUT_OF_MEMORY` error,
the filters of the device may lose the memory they have been using, thus
*all* filters of the device must be committed again. Executing a filter
which has lost its memory returns an `OIDN_ERROR_INVALID_OPERATION`
error instead.

Finally, an image can be filtered by executing the filter with

``` cpp
void oidnExecuteFilter(OIDNFilter filter);
```

which will read the specified input images and produce the denoised
output image.

This function will always block until the filtering operation has been
completed. The following function executes the operation asynchronously:

``` cpp
void oidnExecuteFilterAsync(OIDNFilter filter);
```

For filters created on a SYCL device it is also possible to specify
dependent SYCL events (`depEvents` and `numDepEvents` arguments, may be
`NULL`/0) and get a completion event as well (`doneEvent` argument, may
be `NULL`):

``` cpp
void oidnExecuteSYCLFilterAsync(OIDNFilter filter,
                                const sycl::event* depEvents, int numDepEvents,
                                sycl::event* doneEvent);
```

When filtering asynchronously, the user must ensure correct
synchronization with the device by calling `oidnSyncDevice` before
accessing the output image data or releasing the filter. Failure to do
so will result in undefined behavior.

For filters created on a Direct3D 12 device it is also possible to
record the filter execution into an open direct or compute command list
of the application:

``` cpp
void oidnExecuteD3D12FilterAsync(OIDNFilter filter,
                                 ID3D12GraphicsCommandList* commandList);
```

This function does not block; the filter is executed when the
application executes the command list. The accesses of the filter to the
buffers of its images are not synchronized with the other commands, thus
the application must insert barriers (e.g. UAV barriers) before and
after the filter where its commands access these buffers. Textures must
be transitioned to the states required by the filter (see section
[Textures](#textures)) before recording the filter. The function
modifies the pipeline state, compute root signature, compute root
arguments and descriptor heaps of the command list, thus the application
must set them again before recording further commands that use them.

Command lists containing filter executions must be executed in the order
they were recorded in, and they must be executed before synchronizing
the device (e.g. with `oidnSyncDevice`) or releasing any object used by
them.

Similarly, for filters created on a Vulkan device it is possible to
record the filter execution into a command buffer of the application,
which must be in the recording state and belong to a queue family
supporting compute:

``` cpp
void oidnExecuteVulkanFilterAsync(OIDNFilter filter, VkCommandBuffer commandBuffer);
```

This function does not block; the filter is executed when the
application submits the command buffer. The accesses of the filter to
the buffers of its images are not synchronized with the other commands,
thus the application must insert barriers before and after the filter
where its commands access these buffers, which the filter accesses in
the compute shader stage. Textures must be in the layouts required by
the filter (see section [Textures](#textures)) when the filter is
executed. The function modifies the bound compute pipeline, descriptor
sets and push constants of the command buffer, thus the application must
bind them again before recording further commands that use them.

Command buffers containing filter executions must be submitted once, in
the order they were recorded in, and they must be executed before
synchronizing the device (e.g. with `oidnSyncDevice`) or releasing any
object used by them.

Open Image Denoise 3 uses a significantly improved, kernel prediction
based denoising algorithm, which delivers major improvements in both
image quality and performance compared to previous versions.

The library provides three groups of filters:

  - *Viewport* filters (`RTViewportSpatialDenoise` and
    `RTViewportTemporalDenoiseUpscale`) for interactive and real-time
    rendering, where performance is critical.

  - *Final frame* filters for offline rendering, where the highest
    possible image quality is required.

  - *Lightmap* filter (`RTLightmapDenoise`) for denoising precomputed
    lightmaps.

Only the viewport filters are implemented so far; the final frame and
lightmap filters will be added during the alpha stage.

The filters support denoising images with 1 to 4 channels, where the 4th
channel is intended for the alpha channel.

For higher performance, the viewport filters may compute the output
image with lower than single precision, even if the input and output
images are stored in a single-precision format
(e.g. `OIDN_FORMAT_FLOAT3`).

In the following we first describe the filters, and then the input
images and settings that are common to them.

### RTViewportSpatialDenoise

The `RTViewportSpatialDenoise` filter is a generic ray tracing denoising
filter which is suitable for denoising images rendered with Monte Carlo
ray tracing methods like unidirectional and bidirectional path tracing.
It supports depth of field and motion blur as well. Each frame is
denoised on its own, without using any information from previously
denoised frames, so the filter is *not* temporally stable. For rendering
image sequences in real time, use the `RTViewportTemporalDenoiseUpscale`
filter instead. The filter comes with a set of pre-trained models that
work well with a wide range of ray tracing based renderers and noise
levels.

![](https://openimagedenoise.github.io/images/mazda_4spp_input.jpg)
Example noisy beauty image rendered using unidirectional path tracing
(4 samples per pixel). *Scene by
Evermotion.*

![](https://openimagedenoise.github.io/images/mazda_4spp_oidn.jpg)
Example output beauty image denoised using auxiliary feature images
(albedo and normal)
too.

For denoising *beauty* images, it accepts either a high dynamic range
(HDR) or low dynamic range (LDR) image (`color`) as the main input
image. HDR and LDR images are treated equally, so it is not necessary to
specify which one is used, but the image must always be in linear color
space. In addition to this, it also accepts *auxiliary feature* images,
`albedo` and `normal`, which improve the denoising quality
significantly, preserving more details. These are described in section
[Auxiliary Feature Images](#auxiliary-feature-images).

The filter has certain limitations regarding the supported input images.
Most notably, it cannot denoise images that were not rendered with ray
tracing. Another important limitation is related to anti-aliasing
filters. Most renderers use a high-quality pixel reconstruction filter
instead of a trivial box filter to minimize aliasing artifacts
(e.g. Gaussian, Blackman-Harris). The filter does support such pixel
filters but only if implemented with importance sampling. Weighted pixel
sampling (sometimes called *splatting*) introduces correlation between
neighboring pixels, which causes the denoising to fail (the noise will
not be filtered), thus it is not supported.

The filter can be created by passing `"RTViewportSpatialDenoise"` to the
`oidnNewFilter` function as the filter type. The filter supports the
parameters listed in the table below. All specified images must have the
same dimensions. The output image can be one of the input images
(i.e. in-place denoising is supported), except if the images are
textures. See section [Examples](#examples) for simple code snippets
that demonstrate the usage of the filter.

| Type               | Name       |    Default | Description                                                                                                                                                                                                                                                                                                                                                                                                                             |
| :----------------- | :--------- | ---------: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Image`            | `color`    | *required* | input beauty image (1–4 channels, linear HDR or LDR values in \[0, +∞), values being interpreted such that, after scaling with the `exposure` parameter, a value of 1 corresponds to a luminance level of 100 cd/m²)                                                                                                                                                                                                                    |
| `Image`            | `albedo`   | *required* | input auxiliary image containing the albedo per pixel (1–3 channels, values in \[0, 1\])                                                                                                                                                                                                                                                                                                                                                |
| `Image`            | `normal`   | *required* | input auxiliary image containing the shading normal per pixel (3 channels, world-space or view-space vectors with arbitrary length, values in \[-1, 1\])                                                                                                                                                                                                                                                                                |
| `Image`            | `output`   | *required* | output image (same number of channels as `color`); can be one of the input images, except if these are textures                                                                                                                                                                                                                                                                                                                         |
| `Float` or `Image` | `exposure` |    *unset* | exposure scale applied to the main input image before filtering, without scaling the output too, which can be used to map color values to physical units, e.g. such that a value of 1 corresponds to a luminance level of 100 cd/m² (this affects the quality of the output but *not* the range of the output values); either a value or a 1x1 image (see section [Exposure](#exposure)); if unset, the scale is computed automatically |
| `Bool`             | `cleanAux` |    `false` | the auxiliary feature (albedo, normal) images are noise-free; recommended for highest quality but should *not* be enabled for noisy auxiliary images to avoid residual noise (currently not supported)                                                                                                                                                                                                                                  |
| `Data`             | `weights`  | *optional* | trained model weights blob                                                                                                                                                                                                                                                                                                                                                                                                              |

Parameters supported by the `RTViewportSpatialDenoise` filter.

Note that the set of auxiliary feature images supported by this filter
is currently incomplete: support for the relevant images of the
`RTViewportTemporalDenoiseUpscale` filter (e.g. diffuse and specular
albedo, roughness, depth) will be added to this filter as well.

Also, pre-trained models are currently available only for the
combination of input images listed above, i.e. `color`, `albedo` and
`normal` must all be set, and `cleanAux` must be left disabled. Leaving
out some of the auxiliary images, enabling `cleanAux`, and denoising the
auxiliary feature images themselves (*prefiltering*) will be supported
again before the final release; until then, committing such a filter
raises an error.

### RTViewportTemporalDenoiseUpscale

The `RTViewportTemporalDenoiseUpscale` filter denoises a *sequence* of
frames and optionally upscales the result at the same time, which makes
it suitable for real-time ray tracing, where the renderer produces a low
sample count image at a reduced resolution. Instead of denoising each
frame independently, it reuses its own previous output as a *temporal
history*, which both improves the image quality and makes the result
temporally stable.

Because the history is stored inside the filter object, the same filter
must be reused for all frames of the sequence, and the frames must be
filtered in order. At the beginning of the sequence no special handling
is necessary: the filter automatically detects that it has no history
yet. When the sequence is interrupted (e.g. at a scene cut, or when the
camera is teleported), the history must be explicitly discarded using
the `resetHistory` parameter, otherwise the contents of the previous
shot would bleed into the new one.

The filter needs considerably more information about the scene than the
spatial filter, and *all* of its input images are required: besides the
beauty image, which can be either HDR or LDR, it takes separate
`diffuseAlbedo` and `specularAlbedo` images, the shading `normal` and
the `roughness` of the surfaces, the `depth` (linear or hardware depth),
and per-pixel `motion` vectors. The motion vectors are *backward* 2.5D
motion vectors, i.e. at each pixel of the current frame they point to
the position of the same surface point in the *previous* frame,
expressed in input-resolution pixels, with the third channel holding the
corresponding change in linear depth (previous depth minus current
depth). The filter uses these to reproject the history, and to detect
disocclusions where no history exists.

Upscaling is *optional*: if the output image has the same dimensions as
the input images, the filter only denoises, while if it is larger, the
filter upscales the denoised result to the output resolution as well.
The upscaling factor is not a separate parameter, it is inferred from
the ratio of the output and input image dimensions, which should be the
same for both axes. Any upscaling factor between 1x (no upscaling) and
3x is supported; ratios outside this range are rejected when the filter
is committed.

The filter *expects* the frames to be rendered with a different
sub-pixel camera jitter each frame. The jitter is what enables the
filter to accumulate detail over time that any individual frame is
missing, thus rendering without it results in significantly lower image
quality, especially when upscaling. We recommend generating the jitter
offsets with a Halton sequence (e.g. using base 2 for the horizontal and
base 3 for the vertical axis), which distributes the samples inside the
pixel more evenly than random offsets. The offset used for the current
frame must be passed to the filter with the `jitterOffset` parameter, so
that it can align the history with the current frame.

The filter can be created by passing
`"RTViewportTemporalDenoiseUpscale"` to the `oidnNewFilter` function as
the filter type. The filter supports the parameters listed in the table
below. All input images must have the same dimensions, and the output
image must have the upscaled dimensions. See section
[Examples](#examples) for a code snippet that demonstrates the usage of
the filter.

| Type               | Name             |    Default | Description                                                                                                                                                                                                                                                                                                                                                                                                                             |
| :----------------- | :--------------- | ---------: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Image`            | `color`          | *required* | input beauty image (1–4 channels, linear HDR or LDR values in \[0, +∞), values being interpreted such that, after scaling with the `exposure` parameter, a value of 1 corresponds to a luminance level of 100 cd/m²)                                                                                                                                                                                                                    |
| `Image`            | `diffuseAlbedo`  | *required* | input auxiliary image containing the diffuse albedo per pixel (1–3 channels, values in \[0, 1\])                                                                                                                                                                                                                                                                                                                                        |
| `Image`            | `specularAlbedo` | *required* | input auxiliary image containing the specular albedo per pixel (1–3 channels, values in \[0, 1\])                                                                                                                                                                                                                                                                                                                                       |
| `Image`            | `normal`         | *required* | input auxiliary image containing the shading normal per pixel (3 channels, world-space or view-space vectors with arbitrary length, values in \[-1, 1\])                                                                                                                                                                                                                                                                                |
| `Image`            | `roughness`      | *required* | input auxiliary image containing the surface roughness per pixel (1 channel, values in \[0, 1\])                                                                                                                                                                                                                                                                                                                                        |
| `Image`            | `depth`          | *required* | input auxiliary image containing the linear depth per pixel, i.e. the distance from the camera plane in world units (1 channel, values in (0, +∞\]; non-positive values and NaN are treated as +∞), or the hardware depth per pixel if `hwDepth` is `true`                                                                                                                                                                              |
| `Image`            | `motion`         | *required* | input auxiliary image containing the backward 2.5D motion vectors per pixel (3 channels: the horizontal and vertical screen-space motion in input-resolution pixels, and the change in linear depth); also accepted under the name `motionBack`                                                                                                                                                                                         |
| `Image`            | `output`         | *required* | output image (same number of channels as `color`), at the upscaled resolution                                                                                                                                                                                                                                                                                                                                                           |
| `Bool`             | `hwDepth`        |    `false` | the `depth` image contains hardware depth, i.e. the depth stored in a depth buffer, instead of linear depth (1 channel, values in \[0, 1\])                                                                                                                                                                                                                                                                                             |
| `Bool`             | `invertedDepth`  |    *unset* | the hardware depth is inverted (reverse-Z), i.e. 1 at the near and 0 at the far clip plane (otherwise 0 at the near and 1 at the far clip plane); must be set if `hwDepth` is `true`, and must not be `true` otherwise                                                                                                                                                                                                                  |
| `Float` or `Image` | `exposure`       |    *unset* | exposure scale applied to the main input image before filtering, without scaling the output too, which can be used to map color values to physical units, e.g. such that a value of 1 corresponds to a luminance level of 100 cd/m² (this affects the quality of the output but *not* the range of the output values); either a value or a 1x1 image (see section [Exposure](#exposure)); if unset, the scale is computed automatically |
| `Float`            | `cameraNear`     |    *unset* | distance to the camera near clip plane in world units, which should be greater than 0; must be set if `hwDepth` is `true`, and ignored otherwise                                                                                                                                                                                                                                                                                        |
| `Float`            | `cameraFar`      |    *unset* | distance to the camera far clip plane in world units, or infinity for an infinite far plane; must be set if `hwDepth` is `true`, and ignored otherwise                                                                                                                                                                                                                                                                                  |
| `Float2`           | `jitterOffset`   |     `0, 0` | sub-pixel jitter offset of the current frame, in input-resolution pixels (values in \[-0.5, 0.5\]); `(0, 0)` means no jitter                                                                                                                                                                                                                                                                                                            |
| `Float2`           | `motionScale`    |     `1, 1` | scale applied to the motion vectors read from the `motion` image before they are used; useful when the motion vectors in the buffer are scaled differently than the filter expects, so they can be corrected without regenerating the buffer                                                                                                                                                                                            |
| `Bool`             | `resetHistory`   |    `false` | if set to `true`, the temporal history is discarded the next time the filter is executed, so that frame is denoised as the first frame of a fresh sequence (e.g. at a scene cut); the flag is cleared automatically after that execution                                                                                                                                                                                                |
| `Data`             | `weights`        | *optional* | trained model weights blob                                                                                                                                                                                                                                                                                                                                                                                                              |

Parameters supported by the `RTViewportTemporalDenoiseUpscale` filter.

The `exposure`, `cameraNear`, `cameraFar`, `jitterOffset`, `motionScale`
and `resetHistory` parameters are *per-frame* parameters, which are
consumed at execution time: changing only these and committing the
filter again is cheap, because it does not rebuild the filter. This is
what makes it practical to update the camera parameters of every frame.
Setting an image parameter to another location of an image with the same
size and format (e.g. to another buffer or texture, or to a region at
another position of a texture) is cheap as well, and keeps the temporal
history. Changing anything else, most importantly the size or the format
of the images, may rebuild the filter, which makes the next commit
expensive and discards the temporal history.

### Exposure

The `exposure` parameter of the filters can be set either to a value
with `oidnSetFilterFloat`, or to an image with the same functions as the
other image parameters. An image is the better choice if the exposure is
computed on the GPU: the filter reads it from device memory when it is
executed, thus the application does not have to read it back to the
host, which would introduce latency.

The exposure image must have a size of 1x1 pixels and a single channel.
For example, it can be a value in a buffer:

``` cpp
OIDNBuffer exposureBuffer = oidnNewBuffer(device, sizeof(float));
oidnSetFilterImage(filter, "exposure", exposureBuffer, OIDN_FORMAT_FLOAT, 1, 1, 0, 0, 0);
```

It can be also a 1x1 texture, or one pixel of a larger texture. If the
texture has multiple channels, it must be imported with `numChannels`
set to 1, which selects its first channel.

The same rules apply to the exposure image as to the other images of the
filter: it must be a texture if the others are textures, otherwise a
buffer or a pointer, and the application must ensure that the exposure
has been written before the filter reads it.

Setting the exposure to a value replaces a previously set image, and
vice versa. Unsetting it with `oidnUnsetFilterParam` returns to
computing the exposure automatically. Unlike for the other image
parameters, all these changes are cheap to commit and keep the temporal
history, so they may be made for every frame.

The exposure must be positive and finite. Other values do not raise an
error but result in incorrect output.

### Auxiliary Feature Images

Using auxiliary feature images like albedo and normal helps preserving
fine details and textures in the image thus can significantly improve
denoising quality. These images should typically contain feature values
for the first hit (i.e. the surface which is directly visible) per
pixel. This works well for most surfaces but does not provide any
benefits for reflections and objects visible through transparent
surfaces (compared to just using the color as input). However, this
issue can be usually fixed by storing feature values for a subsequent
hit (i.e. the reflection and/or refraction) instead of the first hit.
For example, it usually works well to follow perfect specular (*delta*)
paths and store features for the first diffuse or glossy surface hit
instead (e.g. for perfect specular dielectrics and mirrors). This can
greatly improve the quality of reflections and transmission. We will
describe this approach in more detail in the following subsections.

The auxiliary feature images should be as noise-free as possible. It is
not a strict requirement but too much noise in the feature images may
cause residual noise in the output. Ideally, these should be completely
noise-free. If this is the case, this should be hinted to the
`RTViewportSpatialDenoise` filter using the `cleanAux` parameter to
ensure the highest possible image quality. But this parameter should be
used with care: if enabled, any noise present in the auxiliary images
will end up in the denoised image as well, as residual noise. Thus,
`cleanAux` should be enabled only if the auxiliary images are guaranteed
to be noise-free. Note that this parameter is currently not supported.

All auxiliary images should use the same pixel reconstruction filter as
the beauty image. Using a properly anti-aliased beauty image but aliased
albedo or normal images will likely introduce artifacts around edges.

#### Albedos

The albedo image is the feature image that usually provides the biggest
quality improvement. It should contain the approximate color of the
surfaces independent of illumination and viewing angle.

![](https://openimagedenoise.github.io/images/mazda_firsthit_512spp_albedo.jpg)
Example albedo image obtained using the first hit. Note that the
albedos of all transparent surfaces are
1.

![](https://openimagedenoise.github.io/images/mazda_nondeltahit_512spp_albedo.jpg)
Example albedo image obtained using the first diffuse or glossy
(non-delta) hit. Note that the albedos of perfect specular (delta)
transparent surfaces are computed as the Fresnel blend of the reflected
and transmitted
albedos.

For simple matte surfaces this means using the diffuse color/texture as
the albedo. For other, more complex surfaces it is not always obvious
what is the best way to compute the albedo, but the denoising filter is
flexible to a certain extent and works well with differently computed
albedos. Thus it is not necessary to compute the strict, exact albedo
values but must be always between 0 and 1.

For metallic surfaces the albedo should be either the reflectivity at
normal incidence (e.g. from the artist friendly metallic Fresnel model)
or the average reflectivity; or if these are constant (not textured) or
unknown, the albedo can be simply 1 as well.

The albedo for dielectric surfaces (e.g. glass) should be either 1 or,
if the surface is perfect specular (i.e. has a delta BSDF), the Fresnel
blend of the reflected and transmitted albedos. The latter usually works
better but only if it does not introduce too much noise. If noise is an
issue, we recommend to split the path into a reflected and a transmitted
path at the first hit, and perhaps fall back to an albedo of 1 for
subsequent dielectric hits. The reflected albedo in itself can be used
for mirror-like surfaces as well.

The albedo for layered surfaces can be computed as the weighted sum of
the albedos of the individual layers. Non-absorbing clear coat layers
can be simply ignored (or the albedo of the perfect specular reflection
can be used as well) but absorption should be taken into account.

The `RTViewportTemporalDenoiseUpscale` filter takes the diffuse and the
specular albedo as two separate images (`diffuseAlbedo` and
`specularAlbedo`) instead of a single combined one, which lets it treat
the two lighting components differently. The following subsections
describe what is expected in each of them.

##### Diffuse Albedo

The diffuse albedo should contain the albedo of the diffuse lobes of the
surface only, i.e. the part of the reflectance that scatters light
widely and is therefore mostly independent of the viewing angle. For
simple matte surfaces this is the diffuse color or texture, and for
layered surfaces it is the weighted sum of the albedos of the diffuse
layers. Surfaces which reflect or transmit light only specularly
(e.g. mirrors, glass) have a diffuse albedo of 0.

Reflectance which is not specular but does not behave like a simple
diffuse lobe either, most importantly subsurface scattering and
translucency, should be included in the diffuse albedo as well.

##### Specular Albedo

The specular albedo should contain the *preintegrated* reflectance of
the glossy and specular lobes, i.e. the fraction of the incoming light,
averaged over all incoming directions, that the surface reflects towards
the camera. Unlike the diffuse albedo, it therefore depends on the
viewing angle, and on how rough the surface is as well.

It should be computed with the same preintegrated environment BRDF
approximation that is commonly used for image based lighting. This takes
three inputs:

  - The specular color of the surface, i.e. its reflectance at normal
    incidence, usually denoted F0. For metals this is the base color of
    the metal, while for dielectrics it is a small and mostly colorless
    value, typically around 0.04.

  - The roughness of the surface, i.e. the same value that is passed in
    the `roughness` image.

  - The cosine of the angle between the shading normal and the direction
    pointing towards the camera.

Renderers which support image based lighting usually already have this
function, either as a 2D lookup texture indexed by the roughness and the
cosine of the viewing angle, which returns a scale and a bias to be
applied to F0, or as an analytic approximation of the same. Either is
suitable, and it is recommended to use the one that the renderer already
uses for shading.

Passing F0 itself is *not* sufficient, because it accounts for neither
the roughness of the surface nor the increase of the Fresnel reflectance
towards grazing angles, both of which the filter expects to be included.

Surfaces which have no specular lobe at all have a specular albedo of 0.

#### Normals

The normal image should contain the shading normals of the surfaces
either in world-space or view-space. It is recommended to include normal
maps to preserve as much detail as possible.

![](https://openimagedenoise.github.io/images/mazda_firsthit_512spp_normal.jpg)
Example normal image obtained using the first hit (the values are
actually in \[−1, 1\] but were mapped to \[0, 1\] for illustration
purposes).

![](https://openimagedenoise.github.io/images/mazda_nondeltahit_512spp_normal.jpg)
Example normal image obtained using the first diffuse or glossy
(non-delta) hit. Note that the normals of perfect specular (delta)
transparent surfaces are computed as the Fresnel blend of the reflected
and transmitted
normals.

Just like any other input image, the normal image should be anti-aliased
(i.e. by accumulating the normalized normals per pixel). The final
accumulated normals do not have to be normalized but must be in the
\[-1, 1\] range (i.e. normals mapped to \[0, 1\] are *not* acceptable
and must be remapped to \[−1, 1\]).

Similar to the albedo, the normal can be stored for either the first or
a subsequent hit (if the first hit has a perfect specular/delta BSDF).

#### Roughness

The roughness image is used by the `RTViewportTemporalDenoiseUpscale`
filter, together with the specular albedo, to tell how sharp the
specular reflections of a surface are.

It must contain the *linear* roughness of the surfaces, i.e. the
perceptually linear, artist facing roughness parameter of physically
based shading models, not the squared roughness (often denoted α) that
microfacet distributions like GGX are actually evaluated with. If the
renderer stores the squared roughness, its square root should be passed
to the filter. The values must be in \[0, 1\], where 0 is a perfectly
smooth, mirror-like surface, and 1 is a fully rough one.

For surfaces with multiple specular lobes the roughness of the dominant
lobe should be used. Like the albedos and the normal, the roughness
should be stored for the same hit, and should be anti-aliased the same
way as the other images.

#### Depth

The depth image is used by the `RTViewportTemporalDenoiseUpscale` filter
to recognize which parts of the previous frame can be reused, so it must
be consistent with the motion vectors described below.

By default, it must contain the *linear* depth of the surfaces in world
units, i.e. the distance of the surface from the *camera plane* along
the viewing direction (the view-space z coordinate), with positive
values in `(0, +∞]`. Note that this is neither the non-linear,
normalized value stored in a hardware depth buffer (which can be passed
instead, see below), nor the radial distance of the surface from the
camera position. Pixels where no surface was hit (e.g. the background)
should contain `+∞` or a very large positive value; non-positive values
(`<= 0`) and `NaN` are treated as `+∞`. Linear depth does not require
the `cameraNear` and `cameraFar` parameters, which are ignored when
`hwDepth` is `false`.

Alternatively, if the `hwDepth` parameter is `true`, the depth image
contains the depth as it is stored in a hardware depth buffer, i.e. the
normalized depth of a perspective projection with the near and far clip
planes given by the `cameraNear` and `cameraFar` parameters (the far
plane may be infinite). These parameters have no default values, so both
must be set. The `invertedDepth` parameter must be set as well, to the
direction of the hardware depth: `true` for *inverted* (reverse-Z)
hardware depth, which is 1 at the near and 0 at the far plane, or
`false` for non-inverted hardware depth, which is 0 at the near and 1 at
the far plane. A surface at the linear depth `z` has the inverted
hardware depth `n * (f - z) / (z * (f - n))`, where `n` and `f` are the
near and far plane distances, which is `n / z` with an infinite far
plane; its non-inverted hardware depth is 1 minus this value. Since the
filter compares the depths of consecutive frames in world units, which
it computes from the hardware depth, the `cameraNear` and `cameraFar`
parameters must match the projection that produced the hardware depth
exactly. Hardware depth should be stored with single precision (e.g. in
a `FLOAT` image or an `R32_FLOAT` texture), as half precision is
insufficient for distant surfaces. For the same reason, inverted
hardware depth is preferable: it is much more precise for distant
surfaces than non-inverted hardware depth. The third channel of the
motion vectors must contain the change in *linear* depth in this case
too.

#### Motion Vectors

The motion image is used by the `RTViewportTemporalDenoiseUpscale`
filter to find, for every pixel of the current frame, the location of
the same surface point in the previous frame, so that the temporal
history can be reprojected.

It must contain *backward* 2.5D motion vectors, which point from the
current frame to the previous one. The first two channels are the
screen-space motion in *input-resolution pixels*: adding the vector to
the coordinates of a pixel of the current frame gives the coordinates of
the corresponding pixel in the previous frame, with the y axis pointing
downwards, in the direction of increasing row index. A surface point
which did not move on the screen thus has a motion of (0, 0).

The third channel is the corresponding change in linear depth: the
linear depth of the surface point in the previous frame minus its linear
depth in the current frame, in the same world units as the `depth`
image. The filter uses this to tell surfaces that merely moved apart
from surfaces that became occluded or disoccluded.

The motion vectors must be computed between the *unjittered* pixel
positions of the two frames. The filter compensates for the sub-pixel
camera jitter itself, using the `jitterOffset` parameter of the current
frame and the jitter it recorded for the previous one, so vectors that
already include the jitter would be corrected for it twice.

Motion vectors are usually computed by transforming the world-space
position of the visible surface point with the view-projection matrix of
the previous frame and subtracting the current pixel position. They must
capture object motion and camera motion alike; for static geometry the
camera transform alone is sufficient. If the application already has
motion vectors but at a different scale (e.g. normalized to the image
size, or in output-resolution pixels), they do not have to be
regenerated: the `motionScale` parameter can be used to convert them.

### Weights

Instead of using the built-in trained models for filtering, it is also
possible to specify user-trained models at runtime. This can be achieved
by passing the model *weights* blob corresponding to the specified set
of features and other filter parameters, produced by the included
training tool.

Note that the weights determine only the values the filter computes
with, not the set of input images it accepts: which input images are
required is a property of the filter type, and remains the same when
user-trained weights are supplied.

# Examples

Intel Open Image Denoise ships with a couple of simple example
applications.

## oidnDenoise

`oidnDenoise` is a minimal working example demonstrating how to use
Intel Open Image Denoise, which can be found at `apps/oidnDenoise.cpp`.
It uses the C++11 convenience wrappers of the C99 API.

This example is a simple command-line application that denoises the
provided image or image sequence, using auxiliary feature images as well
(e.g. albedo and normal). By default the images must be stored in the
[OpenEXR](https://www.openexr.com/) format, or in the [Portable
FloatMap](http://www.pauldebevec.com/Research/HDR/PFM/) (PFM) format or
its half-precision variant (PHM), encoded in little-endian format. To
enable other image formats (e.g. PNG) as well, the project has to be
rebuilt with OpenImageIO support enabled.

Running `oidnDenoise` without any arguments or the `-h` argument will
bring up a list of command-line options.

## oidnBenchmark

`oidnBenchmark` is a basic command-line benchmarking application for
measuring denoising speed, which can be found at
`apps/oidnBenchmark.cpp`.

Running `oidnBenchmark` with the `-h` argument will bring up a list of
command-line options.
