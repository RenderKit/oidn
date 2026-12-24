Compilation
===========

The latest Intel Open Image Denoise sources are always available at the
[Intel Open Image Denoise GitHub repository](http://github.com/OpenImageDenoise/oidn).
The default `master` branch should always point to the latest tested bugfix
release.


Prerequisites
-------------

You can clone the latest Intel Open Image Denoise sources using Git with the
[Git Large File Storage (LFS)](https://git-lfs.github.com/) extension installed:

    git clone --recursive https://github.com/OpenImageDenoise/oidn.git

Please note that installing the Git LFS extension is *required* to correctly
clone the repository. Cloning without Git LFS will seemingly succeed but
actually some of the files will be invalid and thus compilation will fail.

Intel Open Image Denoise currently supports 64-bit Linux and Windows operating
systems. macOS is not supported yet. Before you can build Intel Open Image
Denoise you need the following basic prerequisites:

-   [CMake](http://www.cmake.org) 3.15 or newer

-   A C++17 compiler (we recommend using a Clang-based compiler but also support
    GCC and Microsoft Visual Studio 2019 and newer)

-   Python 3

To build support for GPUs, the following additional prerequisites are needed:

#### SYCL device for Intel GPUs: {-}

-   oneAPI DPC++ Compiler, one of the following versions (other versions might
    work as well but have *not* been validated with Intel Open Image Denoise):
    -   [oneAPI DPC++ Compiler 7.2.0](https://github.com/intel/llvm/releases/tag/v7.2.0)
        or newer. This is the open source version of the compiler.
        [Version 7.0.0](https://github.com/intel/llvm/releases/tag/v7.0.0) is the
        bare minimum, but building with it results in no texture support.
    -   [Intel® oneAPI DPC++/C++ Compiler](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html)
        2026.3 or newer

-   _Optional_: Intel® Graphics Offline Compiler for OpenCL™ Code (OCLOC), if
    building with `OIDN_DEVICE_SYCL_AOT` enabled
    -   Windows:
        Version [2026.2.3 / 32.0.101.9261](https://registrationcenter-download.intel.com/akdlm/IRC_NAS/46944875-4315-4cd1-b35b-3fbfdeec0f70/intel-ocloc-2026.2.3.5_offline.exe)
        or newer as a
        [standalone component of Intel® oneAPI Toolkits](https://www.intel.com/content/www/us/en/developer/articles/tool/oneapi-standalone-components.html),
        which must be extracted and its contents added to the `PATH`.
        Also included with
        [Intel® oneAPI Toolkit](https://www.intel.com/content/www/us/en/developer/tools/oneapi/oneapi-toolkit.html)
        2026.3 or newer.

    -   Linux: Included with
        [Intel® Graphics Compute Runtime for oneAPI Level Zero and OpenCL™ Driver](https://github.com/intel/compute-runtime)
        [26.44.40734.8](https://github.com/intel/compute-runtime/releases/tag/26.44.40734.8)
        or newer (install at least the `intel-ocloc` package).

-   If using Intel® oneAPI DPC++/C++ Compiler:
    [CMake](http://www.cmake.org) 3.25.2 or newer

-   [Ninja](https://ninja-build.org) or Make as the CMake generator. The Visual
    Studio generator is *not* supported.

Depending on your operating system, you can install some required dependencies
using `yum` or `apt-get` on Linux, and [`vcpkg`](https://vcpkg.io) on Windows.
For the other dependencies please download the necessary packages or installers
and follow the included instructions.


Compiling on Linux
------------------

If you are building with SYCL support on Linux, make sure that the DPC++
compiler is properly set up. The open source oneAPI DPC++ Compiler can be
downloaded and simply extracted. However, before using the compiler, the
environment must be set up as described in the
[Get Started Guide](https://github.com/intel/llvm/blob/sycl/sycl/doc/GetStartedGuide.md).

Alternatively, if you have installed Intel® oneAPI DPC++/C++ Compiler instead,
you can set up the compiler by sourcing the `vars.sh` script in the `env`
directory of the compiler install directory, for example,

    source /opt/intel/oneapi/compiler/latest/env/vars.sh

This script will put the `icx` and `icpx` compiler executables from the
Intel® oneAPI DPC++/C++ Compiler in your `PATH`.

-   Create a build directory, and go into it using a command prompt

        mkdir oidn/build
        cd oidn/build

    (We do recommend having separate build directories for different
    configurations such as release, debug, etc.).

-   CMake will use the default compiler, which on most Linux machines is `gcc`,
    but it can be switched to `clang` by executing the following:

        cmake -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ ..

    If you are building with SYCL support, which is enabled by default, you must
    set the DPC++ compiler (`clang`/`clang++` or `icx`/`icpx`) as the C/C++
    compiler here. Note that the compiler variables cannot be changed after the
    first `cmake` or `ccmake` run.

-   Open the CMake configuration dialog

        ccmake ..

-   Make sure to properly set the build mode and enable the components and
    options you need. By default only SYCL device support is built. Then type
    'c'onfigure and 'g'enerate. When back on the command prompt, build the
    library using

        ninja


Compiling on Windows
--------------------

If you are building with SYCL support, make sure that the DPC++ compiler is
properly set up. The open source oneAPI DPC++ Compiler can be downloaded and
simply extracted. However, before using the compiler, the environment must be
set up as described in the
[Get Started Guide](https://github.com/intel/llvm/blob/sycl/sycl/doc/GetStartedGuide.md).

Alternatively, if you have installed Intel® oneAPI DPC++/C++ Compiler instead,
you can either open a regular "Command Prompt" and execute the `vars.bat` script
in the `env` directory of the compiler install directory, for example

    C:\Program Files (x86)\Intel\oneAPI\compiler\latest\env\vars.bat

or simply open the installed "Intel oneAPI command prompt for Intel 64 for Visual Studio".
Either way, the `icx` compiler executable from the Intel® oneAPI DPC++/C++ Compiler
will be added to your `PATH`.

On Windows we highly recommend to use Ninja as the CMake generator because not
all devices can be built using the Visual Studio generator (e.g. SYCL).

-   Create a build directory, and go into it using a Visual Studio command prompt

        mkdir oidn/build
        cd oidn/build

    (We do recommend having separate build directories for different
    configurations such as release, debug, etc.).

-   CMake will use the default compiler, which on most Windows machines is
    MSVC, but it can be switched to `clang` by executing the following:

        cmake -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ ..

    If you are building with SYCL support, which is enabled by default, you must
    set the DPC++ compiler (`clang`/`clang++` or `icx`) as the C/C++ compiler
    here. Note that the compiler variables cannot be changed after the first
    `cmake` or `cmake-gui` run.

-   Open the CMake GUI (`cmake-gui.exe`)

        cmake-gui ..

-   Make sure to properly set the build mode and enable the components and
    options you need. By default only SYCL device support is built. Then click on
    Configure and Generate. When back on the command prompt, build the library
    using

        ninja


CMake Configuration
-------------------

The following list describes the options that can be configured in CMake:

- `CMAKE_BUILD_TYPE`: Can be used to switch between Debug mode
  (Debug), Release mode (Release) (default), and Release mode with
  debug symbols (RelWithDebInfo).

- `OIDN_STATIC_LIB`: Build Open Image Denoise as a hybrid static/shared library
  (OFF by default).

- `OIDN_LIBRARY_NAME`: Specifies the base name of the Open Image Denoise
  library files (`OpenImageDenoise` by default).

- `OIDN_LIBRARY_VERSIONED`: Enable versioning of the Open Image Denoise library
  files, where available (ON by default).

- `OIDN_API_NAMESPACE`: Specifies a namespace to put all Open Image Denoise API
  symbols inside. This is also added as an outer namespace for the C++ wrapper
  API. By default no namespace is used and plain C symbols are exported.

- `OIDN_DEVICE_SYCL`: Enable SYCL device support for Intel GPUs (ON by
  default).

- `OIDN_DEVICE_SYCL_AOT`: Enable ahead-of-time (AOT) compilation for SYCL
  kernels (OFF by default). Turning this on adds dependency on OCLOC at
  build time and increases binary size but decreases initialization time
  at runtime.

- `OIDN_FILTER_RT`: Include the trained weights of the
  `RTViewportSpatialDenoise` and `RTViewportTemporalDenoiseUpscale` filters in
  the build (ON by default). Turning this OFF significantly decreases the size
  of the library binary, while the filters remain functional if the weights are
  set by the user at runtime.

- `OIDN_APPS`: Enable building example and test applications (ON by default).

- `OIDN_APPS_OPENIMAGEIO`: Enable [OpenImageIO](http://openimageio.org/) 2.1 or
  later support in the example and test applications to be able to load/save
  PNG and other image file formats besides PFM, PHM, and OpenEXR (OFF by
  default).

- `OIDN_INSTALL_DEPENDENCIES`: Enable installing the dependencies (e.g. SYCL
  runtime) as well (OFF by default).

- `OIDN_DEPENDENTLOADFLAG`: Value for `DEPENDENTLOADFLAG` linker flag on
  Windows. For more information, see [SECURITY.md](SECURITY.md#security-considerations)

- `OpenImageIO_ROOT`: The path to the OpenImageIO installation (autodetected by
  default).
