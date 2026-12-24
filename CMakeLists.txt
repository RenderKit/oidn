## Copyright 2018 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.15)

# Get the library version
include(cmake/oidn_version.cmake)

# Set the default build type, which must precede project(), where CMake defaults to Debug on Windows
if(NOT CMAKE_BUILD_TYPE)
  if(DEFINED ENV{CMAKE_BUILD_TYPE})
    set(CMAKE_BUILD_TYPE "$ENV{CMAKE_BUILD_TYPE}" CACHE STRING "Choose the build type." FORCE)
  else()
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the build type." FORCE)
  endif()
endif()

# Main project
project(OpenImageDenoise
  VERSION ${OIDN_VERSION}
  LANGUAGES C CXX
)

# Set common paths
set(OIDN_ROOT_SOURCE_DIR ${PROJECT_SOURCE_DIR})
set(OIDN_ROOT_BINARY_DIR ${PROJECT_BINARY_DIR})
set(OIDN_INSTALL_RPATH_PREFIX ${CMAKE_INSTALL_PREFIX})

# Set the CMake module path
list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)

# Common
include(oidn_common)

# Devices
#option(OIDN_DEVICE_CPU "Enable CPU device." ON)
if(NOT APPLE)
  if(OIDN_ARCH STREQUAL "X64")
    #option(OIDN_DEVICE_SYCL "Enable SYCL device." OFF)
    option(OIDN_DEVICE_SYCL "Enable SYCL device." ON)
    #if(WIN32)
    #  option(OIDN_DEVICE_D3D12 "Enable D3D12 device." ON)
    #  option(OIDN_DEVICE_VULKAN "Enable Vulkan device." ON)
    #endif()
  endif()
  #option(OIDN_DEVICE_CUDA "Enable CUDA device." OFF)
  #option(OIDN_DEVICE_HIP "Enable HIP device." OFF)
elseif(OIDN_ARCH STREQUAL "ARM64")
  #option(OIDN_DEVICE_METAL "Enable Metal device." OFF)
endif()

# Textures: supported by the SYCL device on Windows, if the compiler supports ESIMD typed image access
set(OIDN_TEXTURE OFF)
if(WIN32 AND OIDN_DEVICE_SYCL)
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_FLAGS "-fsycl -fsycl-device-only")
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY) # device code is not linked
  check_cxx_source_compiles("
    #include <sycl/sycl.hpp>
    #include <sycl/ext/intel/esimd.hpp>
    using namespace sycl::ext::intel::esimd;
    namespace esimdx = sycl::ext::intel::experimental::esimd;
    using Surface = sycl::accessor<sycl::float4, 2, sycl::access::mode::read, sycl::access::target::image>;
    SYCL_EXTERNAL SYCL_ESIMD_FUNCTION simd<float, 16> load(const Surface& surface, simd<uint32_t, 16> w)
    {
      return esimdx::lsc_gather_rgba_typed<float, 16, rgba_channel_mask::R>(surface, w, w, 0, 0);
    }
  " OIDN_ESIMD_TYPED_IMAGES_SUPPORTED)
  unset(CMAKE_REQUIRED_FLAGS)
  unset(CMAKE_TRY_COMPILE_TARGET_TYPE)
  if(OIDN_ESIMD_TYPED_IMAGES_SUPPORTED)
    set(OIDN_TEXTURE ON)
  endif()
endif()

# Filters
option(OIDN_FILTER_RT "Include trained weights of the RT filter." ON)
#option(OIDN_FILTER_RTLIGHTMAP "Include trained weights of the RTLightmap filter." ON)

# Install
option(OIDN_INSTALL_DEPENDENCIES "Install Open Image Denoise dependencies." OFF)

# Misc
option(OIDN_DEBUG_TEMPORAL_CAPTURE "Enable temporal input capture for integration debugging." OFF)
mark_as_advanced(OIDN_DEBUG_TEMPORAL_CAPTURE)

option(OIDN_WARN_AS_ERRORS "Treat warnings as errors." OFF)
mark_as_advanced(OIDN_WARN_AS_ERRORS)

## -----------------------------------------------------------------------------
## Weights
## -----------------------------------------------------------------------------

set(OIDN_WEIGHTS)

if(OIDN_FILTER_RT)
  list(APPEND OIDN_WEIGHTS
    weights/rtvsd_col_alb_nrm_i8.tza # spatial-only variant
    weights/rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza # temporal + upscaling variant
  )
endif()

if(OIDN_FILTER_RTLIGHTMAP)
  list(APPEND OIDN_WEIGHTS
    weights/rtlightmap_hdr.tza
    weights/rtlightmap_dir.tza
  )
endif()

oidn_generate_cpp_from_blob(OIDN_WEIGHTS_SOURCES "${OIDN_NAMESPACE}::blobs::weights" ${OIDN_WEIGHTS})
if(OIDN_WEIGHTS_SOURCES)
  add_library(OpenImageDenoise_weights OBJECT ${OIDN_WEIGHTS_SOURCES})
  set_target_properties(OpenImageDenoise_weights PROPERTIES OUTPUT_NAME ${OIDN_LIBRARY_NAME}_weights)
  install(TARGETS OpenImageDenoise_weights EXPORT OpenImageDenoise_Exports)
endif()

## -----------------------------------------------------------------------------
## Libraries
## -----------------------------------------------------------------------------

add_subdirectory(common)
add_subdirectory(core)
add_subdirectory(api)
add_subdirectory(devices)

# Export targets from the build tree for external projects
export(EXPORT OpenImageDenoise_Exports
  FILE ${OIDN_BUILD_TREE_EXPORT_FILE}
)

## -----------------------------------------------------------------------------
## Apps
## -----------------------------------------------------------------------------

option(OIDN_APPS "Enable building example and test apps." ON)
if(OIDN_APPS)
  add_subdirectory(apps)
endif()

## -----------------------------------------------------------------------------
## Install and packaging
## -----------------------------------------------------------------------------

# Install headers
install(DIRECTORY include/OpenImageDenoise
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  COMPONENT devel
  PATTERN "*.in" EXCLUDE
)

# Install the generated config.h next to the headers which include it
install(FILES ${PROJECT_BINARY_DIR}/include/OpenImageDenoise/config.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/OpenImageDenoise
  COMPONENT devel
)

# Install documentation
install(
  FILES
    ${PROJECT_SOURCE_DIR}/README.md
    ${PROJECT_SOURCE_DIR}/readme.pdf
    ${PROJECT_SOURCE_DIR}/CHANGELOG.md
    ${PROJECT_SOURCE_DIR}/third-party-programs.txt
    ${PROJECT_SOURCE_DIR}/third-party-programs-DPCPP.txt
    ${PROJECT_SOURCE_DIR}/third-party-programs-oneTBB.txt
  DESTINATION ${CMAKE_INSTALL_DOCDIR}
  COMPONENT lib
)

# Install license
if(OIDN_DEVICE_CUDA AND OIDN_DEVICE_CUDA_API MATCHES "Runtime.*")
  install(
    FILES ${PROJECT_SOURCE_DIR}/doc/BINARY-LICENSE.txt
    RENAME LICENSE.txt
    DESTINATION ${CMAKE_INSTALL_DOCDIR}
    COMPONENT lib
  )
else()
  install(
    FILES ${PROJECT_SOURCE_DIR}/LICENSE.txt
    DESTINATION ${CMAKE_INSTALL_DOCDIR}
    COMPONENT lib
  )
endif()

# Install generic dependencies
if(OIDN_INSTALL_DEPENDENCIES AND CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  get_filename_component(_icx_compiler_dir ${CMAKE_CXX_COMPILER} PATH)

  if(WIN32)
    file(GLOB _icx_deps LIST_DIRECTORIES FALSE
      "${_icx_compiler_dir}/../bin/libmmd.dll"
    )
  else()
    file(GLOB _icx_deps LIST_DIRECTORIES FALSE
      "${_icx_compiler_dir}/../lib/libsvml.so"
      "${_icx_compiler_dir}/../lib/libirng.so"
      "${_icx_compiler_dir}/../lib/libimf.so"
      "${_icx_compiler_dir}/../lib/libintlc.so.?"
    )
  endif()

  oidn_install_lib_files(${_icx_deps})
endif()

# Install CMake configuration files
install(EXPORT OpenImageDenoise_Exports
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/OpenImageDenoise-${OIDN_VERSION}
  FILE OpenImageDenoiseTargets.cmake
  COMPONENT devel
)

include(CMakePackageConfigHelpers)

configure_package_config_file(${CMAKE_CURRENT_SOURCE_DIR}/cmake/Config.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/OpenImageDenoiseConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/OpenImageDenoise-${OIDN_VERSION}
)

write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/OpenImageDenoiseConfigVersion.cmake
  COMPATIBILITY SameMajorVersion)

install(
  FILES
    ${CMAKE_CURRENT_BINARY_DIR}/OpenImageDenoiseConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/OpenImageDenoiseConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/OpenImageDenoise-${OIDN_VERSION}
  COMPONENT devel
)

# Has to be last
include(CPack)
