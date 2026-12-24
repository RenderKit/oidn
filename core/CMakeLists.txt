## Copyright 2018 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)

set(OIDN_CORE_SOURCES
  arena.h
  arena.cpp
  arena_planner.h
  arena_planner.cpp
  autoexposure.h
  buffer.h
  buffer.cpp
  color.h
  color.cpp
  context.h
  context.cpp
  conv.h
  conv.cpp
  conv_block.h
  conv_block.cpp
  data.h
  device_factory.h
  device.h
  device.cpp
  engine.h
  engine.cpp
  exception.h
  exception.cpp
  filter.h
  filter.cpp
  graph.h
  graph.cpp
  heap.h
  heap.cpp
  image_accessor.h
  image_copy.h
  image.h
  image.cpp
  input_embed.h
  input_embed.cpp
  input_pyramid.h
  input_pyramid.cpp
  output_filter.h
  output_filter.cpp
  disocclusion.h
  disocclusion.cpp
  math.h
  module.h
  module.cpp
  op.h
  op.cpp
  progress.h
  progress.cpp
  record.h
  ref.h
  revision.h
  rtlightmap_filter.h
  rtlightmap_filter.cpp
  rtviewport_filter.h
  rtviewport_filter.cpp
  semaphore.h
  subdevice.h
  subdevice.cpp
  tensor.h
  tensor.cpp
  tensor_accessor.h
  tensor_desc.h
  tensor_layout.h
  tensor_reorder.h
  tensor_reorder.cpp
  texture.h
  thread.h
  thread.cpp
  tile.h
  tza.h
  tza.cpp
  kpunet_filter.h
  kpunet_filter.cpp
  vec.h
)

if(OIDN_DEBUG_TEMPORAL_CAPTURE)
  list(APPEND OIDN_CORE_SOURCES debug_capture.h debug_capture.cpp)
endif()

# Fully static build is supported only for the CPU device
if(OIDN_STATIC_LIB AND NOT OIDN_DEVICE_SYCL AND NOT OIDN_DEVICE_D3D12 AND NOT OIDN_DEVICE_VULKAN
   AND NOT OIDN_DEVICE_CUDA AND NOT OIDN_DEVICE_HIP)
  set(OIDN_CORE_LIB_TYPE STATIC)
else()
  set(OIDN_CORE_LIB_TYPE SHARED)
endif()

add_library(OpenImageDenoise_core ${OIDN_CORE_LIB_TYPE} ${OIDN_CORE_SOURCES} ${OIDN_RESOURCE_FILE})

if(OIDN_DEBUG_TEMPORAL_CAPTURE)
  target_sources(OpenImageDenoise_core PRIVATE $<TARGET_OBJECTS:OpenImageDenoise_image_io_exr>)
endif()

# Generate the revision on every build, so it is never stale; the source is rewritten only if it changes
find_package(Git QUIET)
set(OIDN_REVISION_SOURCE ${CMAKE_CURRENT_BINARY_DIR}/revision.cpp)
add_custom_target(OpenImageDenoise_revision
  COMMAND ${CMAKE_COMMAND}
    -D GIT_EXECUTABLE=${GIT_EXECUTABLE}
    -D SOURCE_DIR=${PROJECT_SOURCE_DIR}
    -D INPUT=${CMAKE_CURRENT_SOURCE_DIR}/revision.cpp.in
    -D OUTPUT=${OIDN_REVISION_SOURCE}
    -P ${PROJECT_SOURCE_DIR}/cmake/oidn_revision.cmake
  BYPRODUCTS ${OIDN_REVISION_SOURCE}
  VERBATIM
)
target_sources(OpenImageDenoise_core PRIVATE ${OIDN_REVISION_SOURCE})
add_dependencies(OpenImageDenoise_core OpenImageDenoise_revision)

set_target_properties(OpenImageDenoise_core PROPERTIES
  OUTPUT_NAME ${OIDN_LIBRARY_NAME}_core
)
target_compile_definitions(OpenImageDenoise_core PRIVATE OIDN_LIBRARY_NAME="${OIDN_LIBRARY_NAME}")

if(OIDN_LIBRARY_VERSIONED)
  set_target_properties(OpenImageDenoise_core PROPERTIES VERSION ${PROJECT_VERSION})
  target_compile_definitions(OpenImageDenoise_core PRIVATE OIDN_LIBRARY_VERSIONED)
endif()

target_link_libraries(OpenImageDenoise_core
  PUBLIC
    OpenImageDenoise_common
  PRIVATE
    Threads::Threads ${CMAKE_DL_LIBS}
)

if(TARGET OpenImageDenoise_weights)
  target_link_libraries(OpenImageDenoise_core PRIVATE OpenImageDenoise_weights)
endif()

if(OIDN_CORE_LIB_TYPE STREQUAL "SHARED")
  oidn_export_all_symbols(OpenImageDenoise_core)
endif()

install(TARGETS OpenImageDenoise_core
  EXPORT
    OpenImageDenoise_Exports
  ARCHIVE
    DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT devel
  LIBRARY
    DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT devel
    NAMELINK_SKIP
  RUNTIME
    DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT lib
)
