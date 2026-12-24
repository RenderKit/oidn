Documentation for Planned Features
==================================

This file is **not** part of the built documentation (see `doc/Makefile`). It
holds documentation for planned features that are currently not available:

-   new features, which are *not implemented yet* but have an agreed design;
    this may still change during the implementation, but it only adds new
    functions, filter types and parameters, so it does not break applications
    which use the existing API

-   temporarily disabled features, which exist in the code base, so that their
    documentation can be restored when they are re-enabled instead of being
    rewritten from scratch

-   the Direct3D 12 and Vulkan devices, whose API is already documented but which
    have no implementation

Each section below describes the state of a feature and records where its
documentation belongs (in `doc/api.md`, unless noted otherwise). The design
notes and the open points of the new features are not part of their final
documentation.


AOV Denoising
-------------

Denoising arbitrary output variables (AOVs) with the kernels predicted for the
main image is *not implemented yet*.

### Belongs in: the `Filters` section, after the filter types

### AOV Filters

Renderers often output additional images besides the beauty image, e.g. its
diffuse and specular components, or the contribution of each light group. An
*AOV filter* denoises such an image with the kernels that another filter, its
*main filter*, predicts for its `color` image. This way, all images are denoised
consistently, and the features are extracted only once.

An AOV filter can be created with

    OIDNFilter oidnNewAOVFilter(OIDNFilter filter);

where `filter` is the main filter, which must have been committed. The AOV
filter keeps its main filter alive. It is set up and committed like any other
filter, but it supports only the following parameters:

----------- --------------- ---------- ---------------------------------------------------------------
Type        Name               Default Description
----------- --------------- ---------- ---------------------------------------------------------------
`Image`     `input`         *required* input image (1--4 channels, values in [0, +∞)); must have the
                                       size of the `color` image of the main filter

`Image`     `output`        *required* output image (same number of channels as `input`); must have
                                       the size of the `output` image of the main filter; can be the
                                       `input` image if the sizes are equal

----------- --------------- ---------- ---------------------------------------------------------------
: Parameters supported by AOV filters.

Executing the main filter denoises its `color` image and the images of all its
AOV filters, as a single operation. This applies to all functions which execute
filters, including those which record the execution into a command list or
command buffer. An AOV filter cannot be executed on its own: this raises an
`OIDN_ERROR_INVALID_OPERATION` error.

All AOV filters of the main filter must be committed when the main filter is
executed, otherwise an `OIDN_ERROR_INVALID_OPERATION` error is raised. To stop
denoising an AOV, release its filter.

AOV filters do not support progress monitoring; the callback function must be
set for the main filter instead. Creating an AOV filter from another AOV filter
is an error.

The sum of the separately denoised AOVs is *approximately* equal to the denoised
sum of those AOVs.

#### Changing the Main Filter

The main filter must be committed whenever one of its AOV filters is created or
committed. For example, if the size of the images changes, the new images must
be set for the main filter first, which must then be committed, followed by the
AOV filters.

Committing the main filter does not affect the AOV filters whose image sizes
still match its images. The other AOV filters become uncommitted, so their
images must be set and committed again before executing the main filter.

#### Recurrent Filters

If the main filter is recurrent (e.g. `RTViewportTemporalDenoiseUpscale`), each
AOV filter has its own temporal history, which is discarded together with the
history of the main filter. An AOV filter may be created in the middle of a
sequence, but it starts without a history, so its first frames are noisier.

#### Denoising AOVs in Multiple Executions

If there are many AOVs and the memory is limited, they do not have to be
denoised at once. The images of an AOV filter can be replaced after executing
the main filter, which then must be executed again. The trade-off is that each
of these executions predicts the kernels and denoises the `color` image again.

In this case the `output` image of the main filter must *not* be one of its
input images. Otherwise the next execution would read an already denoised image,
and would predict different kernels for the remaining AOVs.

This is not possible with recurrent filters, whose history advances with every
execution. These must denoise all AOVs of a frame in the same execution.

### Belongs in: the `Examples` section, after `Spatial Denoising (C++11 API)`

### Denoising AOVs (C99 API)

    // Create the main filter, which must be committed before creating its AOV filters
    OIDNFilter filter = oidnNewFilter(device, "RTViewportSpatialDenoise");
    oidnSetFilterImage(filter, "color",  colorBuf,
                       OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0); // beauty
    oidnSetFilterImage(filter, "albedo", albedoBuf,
                       OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0); // auxiliary
    oidnSetFilterImage(filter, "normal", normalBuf,
                       OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0); // auxiliary
    oidnSetFilterImage(filter, "output", outputBuf,
                       OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0); // denoised beauty
    oidnCommitFilter(filter);

    // Create a filter for each AOV
    OIDNFilter diffuseFilter = oidnNewAOVFilter(filter);
    oidnSetFilterImage(diffuseFilter, "input",  diffuseBuf,
                       OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
    oidnSetFilterImage(diffuseFilter, "output", diffuseBuf,
                       OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0); // in-place
    oidnCommitFilter(diffuseFilter);

    OIDNFilter shadowFilter = oidnNewAOVFilter(filter);
    oidnSetFilterImage(shadowFilter, "input",  shadowBuf,
                       OIDN_FORMAT_FLOAT, width, height, 0, 0, 0);
    oidnSetFilterImage(shadowFilter, "output", denoisedShadowBuf,
                       OIDN_FORMAT_FLOAT, width, height, 0, 0, 0);
    oidnCommitFilter(shadowFilter);

    // Filter the beauty image and all AOVs
    oidnExecuteFilter(filter);

If there is not enough memory for all AOVs, they can be denoised one by one:

    for (int i = 0; i < numAOVs; ++i)
    {
      oidnSetFilterImage(aovFilter, "input",  aovBufs[i],
                         OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
      oidnSetFilterImage(aovFilter, "output", aovBufs[i],
                         OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
      oidnCommitFilter(aovFilter); // cheap because the size and the format do not change
      oidnExecuteFilter(filter);   // filters the beauty image again too
    }

### Design Notes

-   **The main filter executes its AOV filters.** This way, the predicted
    kernels are only needed during the execution, and the image can be denoised
    in tiles. If the memory is limited, the AOVs can be denoised in multiple
    executions of the main filter.

-   **The main filter must be committed before creating an AOV filter**,
    similarly to a device, which must be committed before creating a filter.

-   **An uncommitted AOV filter is an error** when the main filter is executed,
    so an AOV is never skipped silently.

-   **The sum of the AOVs is documented as approximate for all filters**, which
    allows small deviations. For example, the recurrent filter clamps the
    history of each image separately. The goal is that the AOVs are denoised
    consistently with the same kernels, not that their sum is exact.

-   **An AOV filter created in the middle of a sequence does not reset the
    history of the main filter.** It only needs its own first frame, which does
    not use the history, like the first frame of the main filter.


Sliding-Window Temporal Filtering
---------------------------------

Temporal filters for final frame rendering (`RTFinalframeTemporalDenoise`),
which filter a sliding window of past and future frames, are *not implemented
yet*.

### Belongs in: the `Filters` section, after the functions for setting parameters

### Time Steps

Some temporal filters produce an output frame from multiple input frames: the
current frame and a few frames before and after it. The inputs of these filters
are set separately for each frame, which is identified by its *time step*
relative to the current frame: 0 is the current frame, -1 the previous one, and
1 the next one.

The range of the supported time steps, which includes 0, can be queried with
`oidnGetFilterInt` using the following read-only parameters:

----------- --------------- ------------------------------------------------------
Type        Name            Description
----------- --------------- ------------------------------------------------------
`Int`       `minTimeStep`   the earliest supported time step (0 or negative)

`Int`       `maxTimeStep`   the latest supported time step (0 or positive)
----------- --------------- ------------------------------------------------------
: Parameters of the supported time steps.

These parameters exist only for the filters which support multiple input frames.

The parameters of a frame can be set and unset with

    void oidnSetFilterImageAtTimeStep(OIDNFilter filter, const char* name, int timeStep,
                                      OIDNBuffer buffer, OIDNFormat format,
                                      size_t width, size_t height,
                                      size_t byteOffset,
                                      size_t pixelByteStride, size_t rowByteStride);

    void oidnSetSharedFilterImageAtTimeStep(OIDNFilter filter, const char* name, int timeStep,
                                            void* devPtr, OIDNFormat format,
                                            size_t width, size_t height,
                                            size_t byteOffset,
                                            size_t pixelByteStride, size_t rowByteStride);

    void oidnSetFilterTextureAtTimeStep(OIDNFilter filter, const char* name, int timeStep,
                                        OIDNTexture texture,
                                        size_t x, size_t y, size_t width, size_t height);

    void oidnSetFilterFloatAtTimeStep(OIDNFilter filter, const char* name, int timeStep,
                                      float value);

    void oidnUnsetFilterParamAtTimeStep(OIDNFilter filter, const char* name, int timeStep);

These are equivalent to the functions without the `AtTimeStep` suffix, which set
and unset the parameters at time step 0. Using a time step outside the supported
range is an error.

Only the input images and the `exposure` belong to a frame. The `output` image
and the other parameters apply to the filter as a whole, so setting them at a
time step other than 0 is an error.

Only the inputs at time step 0 are required. The other frames are optional, e.g.
because they do not exist at the beginning and at the end of a sequence, but
there must be no gaps between the frames which are set.

The frames can be set in any order, and the output frames can be filtered in any
order as well. The filter has no temporal history, so nothing has to be reset
when switching to another sequence.

#### Advancing to Another Frame

Consecutive output frames share most of their input frames. Instead of setting
all of these again, the frames which have been already set can be moved to their
new time steps with

    void oidnAdvanceFilterTimeSteps(OIDNFilter filter, int numTimeSteps);

which moves the parameters set at time step `i` to `i - numTimeSteps`. For
example, if `numTimeSteps` is 1, the next frame becomes the current one. The
parameters which leave the supported range are unset, and the parameters which
do not belong to a frame, like the `output` image, do not change. Negative
values move backward in time. Like any other parameter change, this must be
committed.

Calling this function is entirely optional. It is equivalent to setting the
parameters again at their new time steps, but it enables the filter to
*potentially* reuse data from previous executions. Therefore, the contents of
the moved images must not have been modified since the last execution, unless
they are set again.

#### Motion Vectors

At each time step, `motionBack` contains the motion vectors which point from
that frame to the previous one, and `motionFore` those which point to the next
one. The number of channels of the image specifies whether these are 2D (2
channels) or 2.5D (3 channels) motion vectors.

`motionBack` is not required for the earliest frame which is set, and neither is
`motionFore` for the latest one, as these point to frames which are not
available to the filter. If they are set, they are ignored.

#### AOV Filters

The `input` image of an AOV filter must be set at the same time steps as the
`color` image of its main filter. Advancing the main filter also advances all
its AOV filters, which must be committed as well. Advancing an AOV filter on its
own is an error.

If an AOV filter is used for denoising multiple AOVs one after another, its
`input` images must be set again at all time steps for each AOV.

### Belongs in: the `Examples` section, after `Temporal Denoising and Upscaling (C++11 API)`

### Denoising a Sequence of Final Frames (C99 API)

The set of input images is a placeholder.

    // Sets all images of a frame at a time step, or unsets them if the frame does not exist
    void setFrame(OIDNFilter filter, int timeStep, const Frame* frame)
    {
      const char* names[] = {"color", "albedo", "normal", "motionBack", "motionFore"};

      for (int i = 0; i < 5; ++i)
      {
        if (frame)
          oidnSetFilterImageAtTimeStep(filter, names[i], timeStep, frame->buffers[i],
                                       OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
        else
          oidnUnsetFilterParamAtTimeStep(filter, names[i], timeStep);
      }
    }

    ...

    OIDNFilter filter = oidnNewFilter(device, "RTFinalframeTemporalDenoise");
    const int minTimeStep = oidnGetFilterInt(filter, "minTimeStep"); // e.g. -3
    const int maxTimeStep = oidnGetFilterInt(filter, "maxTimeStep"); // e.g. 3

    for (int frame = 0; frame < numFrames; ++frame)
    {
      // Set all input frames; getFrame returns NULL for frames outside the sequence
      for (int i = minTimeStep; i <= maxTimeStep; ++i)
        setFrame(filter, i, getFrame(frame + i));

      oidnSetFilterImage(filter, "output", outputBufs[frame],
                         OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
      oidnCommitFilter(filter);
      oidnExecuteFilter(filter);
    }

If the frames are denoised in order, it is enough to set the new input frame,
which is potentially faster:

    for (int frame = 0; frame < numFrames; ++frame)
    {
      if (frame == 0)
      {
        for (int i = minTimeStep; i <= maxTimeStep; ++i)
          setFrame(filter, i, getFrame(i));
      }
      else
      {
        oidnAdvanceFilterTimeSteps(filter, 1);
        setFrame(filter, maxTimeStep, getFrame(frame + maxTimeStep));
      }

      oidnSetFilterImage(filter, "output", outputBufs[frame],
                         OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
      oidnCommitFilter(filter);
      oidnExecuteFilter(filter);
    }

### Design Notes

-   **The window is explicit and relative to the current frame**, so it is
    always clear which frames are used by the filter.

-   **Advancing is optional**, and the documentation must not promise that it
    makes the filter faster. Applications can always set all frames themselves.

-   **`minTimeStep` and `maxTimeStep` are separate** to support asymmetric
    windows, e.g. only past frames.

-   **`motion` is an alias of `motionBack` in the recurrent filter**, which
    supports only backward motion, for which `motion` is the common name.

-   **`albedo` and `diffuseAlbedo` are not interchangeable**: `albedo` is the
    joint diffuse and specular albedo.

-   **The final frame filters do not have jitter, camera and depth parameters.**
    `exposure` is the only number which belongs to a frame, so there is no
    `AtTimeStep` function for the other parameter types.

-   **A memory limit (`maxMemoryMB`) will be supported only by the final frame
    filters**, not by the viewport filters.

### Open Points

-   The input images and the range of time steps of the
    `RTFinalframeTemporalDenoise` filter.

-   Whether the same images must be set, with the same size and format, for all
    frames (except for the motion vectors at the ends of the window).

-   Whether the functions with time steps are supported by the filters which
    have only a single input frame. The proposal is to accept time step 0, which
    is equivalent to the functions without a time step, and to raise an error
    for other time steps and for advancing.


Prefiltering
------------

Prefiltering requires models for denoising the auxiliary feature images on their
own, which are not shipped at the moment. The `cleanAux` filter parameter is
still documented in `api.md`, but the prose and the example below, which explain
how to produce clean auxiliary images, are excluded until prefiltering works
again.

### Belongs in: the `Examples` section, after `Spatial Denoising (C++11 API)`

The snippet below has already been updated to the 3.0 API (`RT` renamed to
`RTViewportSpatialDenoise`, the removed `hdr` parameter dropped).

### Denoising with Prefiltering (C++11 API)

    // Create a filter for denoising a beauty (color) image using prefiltered auxiliary images too
    oidn::FilterRef filter = device.newFilter("RTViewportSpatialDenoise");
    filter.setImage("color",  colorBuf,  oidn::Format::Float3, width, height); // beauty
    filter.setImage("albedo", albedoBuf, oidn::Format::Float3, width, height); // auxiliary
    filter.setImage("normal", normalBuf, oidn::Format::Float3, width, height); // auxiliary
    filter.setImage("output", outputBuf, oidn::Format::Float3, width, height); // denoised beauty
    filter.set("cleanAux", true); // auxiliary images will be prefiltered
    filter.commit();

    // Create a separate filter for denoising an auxiliary albedo image (in-place)
    oidn::FilterRef albedoFilter = device.newFilter("RTViewportSpatialDenoise"); // same filter type as for beauty
    albedoFilter.setImage("albedo", albedoBuf, oidn::Format::Float3, width, height);
    albedoFilter.setImage("output", albedoBuf, oidn::Format::Float3, width, height);
    albedoFilter.commit();

    // Create a separate filter for denoising an auxiliary normal image (in-place)
    oidn::FilterRef normalFilter = device.newFilter("RTViewportSpatialDenoise"); // same filter type as for beauty
    normalFilter.setImage("normal", normalBuf, oidn::Format::Float3, width, height);
    normalFilter.setImage("output", normalBuf, oidn::Format::Float3, width, height);
    normalFilter.commit();

    // Prefilter the auxiliary images
    albedoFilter.execute();
    normalFilter.execute();

    // Filter the beauty image
    filter.execute();


### Belongs in: the `Auxiliary Feature Images` section, after the `cleanAux` paragraph

> Usually it is difficult to provide clean feature images, and some residual
> noise might be present in the output even with `cleanAux` being disabled. To
> eliminate this noise and to even improve the sharpness of texture details, the
> auxiliary images should be first denoised in a prefiltering step. Then, these
> denoised auxiliary images could be used for denoising the beauty image. Since
> these are now noise-free, the `cleanAux` parameter should be enabled. See
> section [Denoising with Prefiltering (C++11 API)] for a simple code example.
> Prefiltering makes denoising much more expensive but if there are multiple
> color AOVs to denoise, the prefiltered auxiliary images can be reused for
> denoising multiple AOVs, amortizing the cost of the prefiltering step.
>
> Thus, for final-frame denoising, where the best possible image quality is
> required, it is recommended to prefilter the auxiliary features if they are
> noisy and enable the `cleanAux` parameter. Denoising with noisy auxiliary
> features should be reserved for previews and interactive rendering.

### Belongs in: the `Albedos` subsection

The sentence about dielectric albedos currently reads "The latter usually works
better but only if it does not introduce too much noise." When prefiltering is
restored, append "or the albedo is prefiltered" to it, as in 2.x.


RTLightmapDenoise Filter
------------------------

The `RTLightmapDenoise` filter is not registered in `Device::newFilter` at the
moment (the registration is commented out in `core/device.cpp`), so creating it
raises an error. The section below is the 2.x documentation, with the filter
renamed from `RTLightmap` to its final 3.0 name.

Note that the parameter table has not been fully reviewed against the 3.0
changes yet. The `hdr`/`inputScale` parameters have been removed, and the
`quality`, `maxMemoryMB`, `tileAlignment` and `tileOverlap` rows were dropped
along with the corresponding parameters in `api.md`; restore them here only if
those parameters are re-enabled.

### Belongs in: the `Filters` section, after `RTViewportTemporalDenoiseUpscale`

### RTLightmapDenoise

The `RTLightmapDenoise` filter is a variant of the viewport denoising filters
optimized for denoising color and normalized directional (e.g. spherical
harmonics) lightmaps.

The filter can be created by passing `"RTLightmapDenoise"` to the
`oidnNewFilter` function as the filter type. The filter supports the following
parameters:

----------- --------------- ---------- ---------------------------------------------------------------
Type        Name               Default Description
----------- --------------- ---------- ---------------------------------------------------------------
`Image`     `color`         *required* input beauty image (1--4 channels, linear HDR or LDR values
                                       in [0, +∞), interpreted such that, after scaling with the
                                       `exposure` parameter, a value of 1 corresponds to a luminance
                                       level of 100 cd/m²; directional values in [-1, 1])

`Image`     `output`        *required* output image (same number of channels as `color`); can be the
                                       `color` image, except if it is a texture

`Bool`      `directional`      `false` whether the input contains normalized coefficients (in [-1, 1])
                                       of a directional lightmap (e.g. normalized L1 or higher
                                       spherical harmonics band with the L0 band divided out)

`Float` or  `exposure`         *unset* exposure scale applied to the input color values before
`Image`                                filtering, without scaling the output too (applies to color
                                       inputs only, i.e. not in directional mode), which can be used to
                                       map color values to physical units (this affects the quality of
                                       the output but *not* the range of the output values); either a
                                       value or a 1x1 image (see section [Exposure]); if unset, the
                                       scale is computed automatically

`Data`      `weights`       *optional* trained model weights blob

----------- --------------- ---------- ---------------------------------------------------------------
: Parameters supported by the `RTLightmapDenoise` filter.


Direct3D 12 and Vulkan Devices
------------------------------

The Direct3D 12 and Vulkan backends are *not implemented yet*. Their API is
declared in `oidn.h` and `oidn.hpp` and documented in `doc/api.md`, but these
devices are never supported, and the `OIDN_DEVICE_D3D12` and `OIDN_DEVICE_VULKAN`
CMake options are commented out in `CMakeLists.txt`. The text below depends on the
implementation, so it must be reviewed before using it.

### Belongs in: the `Buffers` section, in the note about the supported storage modes

> Note that the host and device storage modes are supported by all devices
> (except Direct3D 12 and Vulkan devices, which support only device storage) but
> managed storage is an optional feature.

### Belongs in: the `Filters` section, at the end of the description of progress monitoring

Direct3D 12 and Vulkan devices do not support progress monitoring, and setting a
callback function returns an `OIDN_ERROR_INVALID_OPERATION` error.

### Belongs in: the `Filters` section, in the descriptions of recording filters

Asynchronous buffer operations submitted to the internal queue of the device (e.g.
`oidnWriteBufferAsync`) are waited for on the host before recording.

### Belongs in: the `Compiling on Windows` section of `doc/compilation.md`

The sentence about the device support built by default must be updated if these
devices are enabled by default.

### Belongs in: `CHANGELOG.md`

The supported GPUs and operating systems must be added.

-   Added a Direct3D 12 device backend (`OIDN_DEVICE_TYPE_D3D12`). Filters can be
    recorded directly into command lists of the application with the new
    `oidnExecuteD3D12FilterAsync` API function, and buffers can be imported with
    `oidnNewSharedBufferFromD3D12`. Devices are created from an application
    `ID3D12Device` with `oidnNewD3D12Device`
-   Added a Vulkan device backend (`OIDN_DEVICE_TYPE_VULKAN`). Filters can be
    recorded directly into command buffers of the application with the new
    `oidnExecuteVulkanFilterAsync` API function, and buffers can be imported with
    `oidnNewSharedBufferFromVulkan`. Devices are created from an application
    `VkDevice` and a queue for internal operations with `oidnNewVulkanDevice`


System Requirements for Non-Intel GPUs
--------------------------------------

GPUs from other vendors are not supported at the moment, and the architectures
and models to be supported are still to be determined. The requirements below
are from the 2.x documentation, so they must be reviewed before restoring them.

### Belongs in: the `System Requirements` section of `doc/overview.md`, at the end

For NVIDIA GPU support, please also install the latest
[NVIDIA graphics drivers](https://www.nvidia.com/en-us/geforce/drivers/):

-   Windows: Version 528.33 or newer

-   Linux: Version 525.60.13 or newer

For AMD GPU support, please also install the latest
[AMD graphics drivers](https://www.amd.com/en/support):

-   Windows: AMD Software: Adrenalin Edition 25.30.02.01 or newer

-   Linux: [Radeon Software for Linux](https://www.amd.com/en/support/download/linux-drivers.html)
    version 25.30.1 or newer

For Apple GPU support, macOS Ventura or newer is required.


Building CPU, CUDA, HIP, and Metal Device Support
-------------------------------------------------

The `OIDN_DEVICE_CPU`, `OIDN_DEVICE_CUDA`, `OIDN_DEVICE_HIP`, and
`OIDN_DEVICE_METAL` CMake options are commented out in `CMakeLists.txt`, so
these devices cannot be built at the moment. The text below is from the 2.x
documentation, so the versions must be reviewed before restoring it.

### Belongs in: the `Prerequisites` section of `doc/compilation.md`, before the SYCL device

#### CPU device: {-}

-   [Intel® SPMD Program Compiler (ISPC)](http://ispc.github.io) 1.30.0 or
    newer. Please obtain a release of ISPC from the
    [ISPC downloads page](https://ispc.github.io/downloads.html). The build
    system looks for ISPC in the `PATH` and in the directory right "next to" the
    checked-out Intel Open Image Denoise sources. For example, if Intel Open
    Image Denoise is in `~/Projects/oidn`, ISPC will also be searched in
    `~/Projects/ispc-v1.30.0-linux`. Alternatively set the CMake variable
    `ISPC_EXECUTABLE` to the location of the ISPC compiler.

-   [Intel® Threading Building Blocks](https://github.com/uxlfoundation/oneTBB)
    (TBB) 2017 or newer

### Belongs in: the `Prerequisites` section of `doc/compilation.md`, after the SYCL device

#### CUDA device for NVIDIA GPUs: {-}

-   [CMake](http://www.cmake.org) 3.18 or newer

-   [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) 12.8 or newer

#### HIP device for AMD GPUs: {-}

-   [CMake](http://www.cmake.org) 3.21 or newer

-   [Ninja](https://ninja-build.org) or Make as the CMake generator. The Visual
    Studio generator is *not* supported.

-   [AMD ROCm (HIP SDK)](https://rocm.docs.amd.com) v6.4.2 or newer.

#### Metal device for Apple GPUs: {-}

-   [CMake](http://www.cmake.org) 3.21 or newer

-   [Xcode](https://developer.apple.com/xcode/) 15.0 or newer

TBB was also mentioned as an example of the dependencies which can be installed
with a package manager, and in the description of `OIDN_INSTALL_DEPENDENCIES`.

### Belongs in: the `Compiling on Linux` and `Compiling on Windows` sections of `doc/compilation.md`

The sentence about the device support built by default must be updated when the
CPU device is re-enabled. It was "By default only CPU support is built, so SYCL
and other device support must be enabled manually".

### Belongs in: the `CMake Configuration` section of `doc/compilation.md`

- `OIDN_STATIC_LIB`: Build Open Image Denoise as a static (if only CPU support
  is enabled) or a hybrid static/shared (if GPU support is enabled as well)
  library.

- `OIDN_DEVICE_CPU`: Enable CPU device support (ON by default).

- `OIDN_DEVICE_CUDA`: Enable CUDA device support for NVIDIA GPUs (OFF by
  default).

- `OIDN_DEVICE_CUDA_API`: Use the CUDA driver API (`Driver`, default), the
  static CUDA runtime library (`RuntimeStatic`), or the shared CUDA runtime
  library (`RuntimeShared`).

- `OIDN_DEVICE_HIP`: Enable HIP device support for AMD GPUs (OFF by
  default).

- `OIDN_DEVICE_METAL`: Enable Metal device support for Apple GPUs (OFF by
  default).

- `TBB_ROOT`: The path to the TBB installation (autodetected by default).

- `ROCM_PATH`: The path to the ROCm installation (autodetected by default).


ARM64 and macOS Support
-----------------------

None of the devices which can be built at the moment support ARM64 CPUs or
macOS, so these were removed from the system requirements. Restore them when a
device which supports them is re-enabled.

### Belongs in: the `System Requirements` section of `doc/overview.md`

> You need an Intel® 64 (with SSE4.1) or ARM64 architecture compatible CPU to run
> Intel Open Image Denoise, and you need a 64-bit Windows, Linux, or macOS
> operating system as well.

### Belongs in: the `Prerequisites` section of `doc/compilation.md`

> Intel Open Image Denoise currently supports 64-bit Linux, Windows, and macOS
> operating systems.

> [...] using `yum` or `apt-get` on Linux, [Homebrew](https://brew.sh) or
> [MacPorts](https://www.macports.org) on macOS, and [`vcpkg`](https://vcpkg.io)
> on Windows.

### Belongs in: the `Compiling on Linux` section of `doc/compilation.md`

The section was called `Compiling on Linux/macOS`.

### Belongs in: `doc/downloads.md`, after the Linux package

For macOS we provide Intel Open Image Denoise precompiled for Intel processors and Apple silicon as separate TGZ archives:

[oidn-<OIDN_VERSION>.x86_64.macos.tar.gz](https://github.com/OpenImageDenoise/oidn/releases/download/v<OIDN_VERSION>/oidn-<OIDN_VERSION>.x86_64.macos.tar.gz)

[oidn-<OIDN_VERSION>.arm64.macos.tar.gz](https://github.com/OpenImageDenoise/oidn/releases/download/v<OIDN_VERSION>/oidn-<OIDN_VERSION>.arm64.macos.tar.gz)


CMake Options
-------------

The `OIDN_FILTER_RTLIGHTMAP` CMake option is commented out in `CMakeLists.txt`,
so its bullet was removed from `doc/compilation.md`. Restore it together with the
filter:

> - `OIDN_FILTER_RTLIGHTMAP`: Include the trained weights of the
>   `RTLightmapDenoise` filter in the build (ON by default).
