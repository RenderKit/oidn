## Copyright 2020 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

include(CMakeDependentOption)

set(OIDN_UTILS_SOURCES
  arg_parser.h
  arg_parser.cpp
  device_info.h
  image_buffer.h
  image_buffer.cpp
  image_io.h
  image_io.cpp
  random.h
)

if(NOT OIDN_API_NAMESPACE)
  list(APPEND OIDN_UTILS_SOURCES dummy.c)
endif()

add_library(OpenImageDenoise_utils STATIC ${OIDN_UTILS_SOURCES})
set_target_properties(OpenImageDenoise_utils PROPERTIES OUTPUT_NAME ${OIDN_LIBRARY_NAME}_utils)
target_link_libraries(OpenImageDenoise_utils PUBLIC OpenImageDenoise_common OpenImageDenoise)

# Textures
if(OIDN_TEXTURE)
  target_sources(OpenImageDenoise_utils PRIVATE texture_context.h texture_context.cpp)
  # SYCL devices share D3D12 textures through Win32 handles
  if(OIDN_DEVICE_D3D12 OR OIDN_DEVICE_SYCL)
    target_sources(OpenImageDenoise_utils PRIVATE d3d12_textures.h d3d12_textures.cpp)
    target_compile_definitions(OpenImageDenoise_utils PUBLIC OIDN_APPS_D3D12_TEXTURES)
    target_link_libraries(OpenImageDenoise_utils PUBLIC d3d12 dxgi)
  endif()
  if(OIDN_DEVICE_VULKAN)
    find_package(Vulkan REQUIRED)
    target_sources(OpenImageDenoise_utils PRIVATE vulkan_textures.h vulkan_textures.cpp)
    target_link_libraries(OpenImageDenoise_utils PUBLIC Vulkan::Vulkan)
  endif()
endif()

# OpenImageIO
option(OIDN_APPS_OPENIMAGEIO "Enable OpenImageIO support in example and test apps." OFF)
if(OIDN_APPS_OPENIMAGEIO)
  find_package(OpenImageIO CONFIG REQUIRED)
  target_compile_definitions(OpenImageDenoise_utils PRIVATE OIDN_USE_OPENIMAGEIO)
  target_link_libraries(OpenImageDenoise_utils PRIVATE OpenImageIO::OpenImageIO)
else()
  target_sources(OpenImageDenoise_utils PRIVATE $<TARGET_OBJECTS:OpenImageDenoise_image_io_exr>)
endif()
