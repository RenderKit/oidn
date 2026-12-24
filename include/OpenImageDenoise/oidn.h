// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

#include "config.h"

#if defined(__cplusplus)
  #if defined(SYCL_LANGUAGE_VERSION)
    #include <sycl/sycl.hpp>
    #define OIDN_SYCL_HPP
  #elif defined(SYCL_FEATURE_SET_FULL) || defined(SYCL_FEATURE_SET_REDUCED)
    #define OIDN_SYCL_HPP // not using a SYCL compiler but SYCL headers are included
  #else
    namespace sycl
    {
      class device;
      class queue;
      class event;
    }
  #endif
#endif

typedef struct CUstream_st* cudaStream_t;
typedef struct ihipStream_t* hipStream_t;

#if defined(__OBJC__)
  @protocol MTLDevice;
  @protocol MTLCommandQueue;
  @protocol MTLBuffer;

  typedef id<MTLDevice> MTLDevice_id;
  typedef id<MTLCommandQueue> MTLCommandQueue_id;
  typedef id<MTLBuffer> MTLBuffer_id;
#else
  typedef void* MTLDevice_id;
  typedef void* MTLCommandQueue_id;
  typedef void* MTLBuffer_id;
#endif

struct ID3D12Device;
struct ID3D12Resource;
struct ID3D12GraphicsCommandList;

struct VkInstance_T;
struct VkPhysicalDevice_T;
struct VkDevice_T;
struct VkQueue_T;
struct VkBuffer_T;
struct VkImage_T;
struct VkImageView_T;
struct VkCommandBuffer_T;

OIDN_API_NAMESPACE_BEGIN

typedef unsigned int OIDNFlags;

// -------------------------------------------------------------------------------------------------
// Physical Device
// -------------------------------------------------------------------------------------------------

#define OIDN_UUID_SIZE 16u // size of a universally unique identifier (UUID) of a physical device
#define OIDN_LUID_SIZE 8u  // size of a locally unique identifier (LUID) of a physical device

// Returns the number of supported physical devices.
OIDN_API int oidnGetNumPhysicalDevices(void);

// Gets a boolean parameter of the physical device.
OIDN_API bool oidnGetPhysicalDeviceBool(int physicalDeviceID, const char* name);

// Gets an integer parameter of the physical device.
OIDN_API int oidnGetPhysicalDeviceInt(int physicalDeviceID, const char* name);

// Gets an unsigned integer parameter of the physical device.
OIDN_API unsigned int oidnGetPhysicalDeviceUInt(int physicalDeviceID, const char* name);

// Gets a string parameter of the physical device.
OIDN_API const char* oidnGetPhysicalDeviceString(int physicalDeviceID, const char* name);

// Gets an opaque data parameter of the physical device.
OIDN_API const void* oidnGetPhysicalDeviceData(int physicalDeviceID, const char* name,
                                               size_t* byteSize);

// -------------------------------------------------------------------------------------------------
// Device
// -------------------------------------------------------------------------------------------------

// Device types
typedef enum
{
  OIDN_DEVICE_TYPE_DEFAULT = 0, // select device automatically

  OIDN_DEVICE_TYPE_CPU    = 1, // CPU device
  OIDN_DEVICE_TYPE_SYCL   = 2, // SYCL device
  OIDN_DEVICE_TYPE_CUDA   = 3, // CUDA device
  OIDN_DEVICE_TYPE_HIP    = 4, // HIP device
  OIDN_DEVICE_TYPE_METAL  = 5, // Metal device
  OIDN_DEVICE_TYPE_D3D12  = 6, // Direct3D 12 device
  OIDN_DEVICE_TYPE_VULKAN = 7, // Vulkan device
} OIDNDeviceType;

// Error codes
typedef enum
{
  OIDN_ERROR_NONE                 = 0, // no error occurred
  OIDN_ERROR_UNKNOWN              = 1, // an unknown error occurred
  OIDN_ERROR_INVALID_ARGUMENT     = 2, // an invalid argument was specified
  OIDN_ERROR_INVALID_OPERATION    = 3, // the operation is not allowed
  OIDN_ERROR_OUT_OF_MEMORY        = 4, // not enough memory to execute the operation
  OIDN_ERROR_UNSUPPORTED_HARDWARE = 5, // the hardware (e.g. CPU) is not supported
  OIDN_ERROR_CANCELLED            = 6, // the operation was cancelled by the user
} OIDNError;

// Error callback function
typedef void (*OIDNErrorFunction)(void* userPtr, OIDNError code, const char* message);

// Device handle
typedef struct OIDNDeviceImpl* OIDNDevice;

// Returns whether the CPU device is supported.
OIDN_API bool oidnIsCPUDeviceSupported(void);

#if defined(__cplusplus)
// Returns whether the specified SYCL device is supported.
OIDN_API bool oidnIsSYCLDeviceSupported(const sycl::device* device);
#endif

// Returns whether the specified CUDA device is supported.
OIDN_API bool oidnIsCUDADeviceSupported(int deviceID);

// Returns whether the specified HIP device is supported.
OIDN_API bool oidnIsHIPDeviceSupported(int deviceID);

// Returns whether the specified Metal device is supported.
OIDN_API bool oidnIsMetalDeviceSupported(MTLDevice_id device);

// Returns whether the specified Direct3D 12 device is supported.
OIDN_API bool oidnIsD3D12DeviceSupported(struct ID3D12Device* device);

// Returns whether the specified Vulkan physical device is supported.
OIDN_API bool oidnIsVulkanDeviceSupported(struct VkInstance_T* instance,
                                          struct VkPhysicalDevice_T* physicalDevice);

// Creates a device of the specified type.
OIDN_API OIDNDevice oidnNewDevice(OIDNDeviceType type);

// Creates a device from a physical device specified by its ID (0 to oidnGetNumPhysicalDevices()-1).
OIDN_API OIDNDevice oidnNewDeviceByID(int physicalDeviceID);

// Creates a device from a physical device specified by its UUID.
OIDN_API OIDNDevice oidnNewDeviceByUUID(const void* uuid);

// Creates a device from a physical device specified by its LUID.
OIDN_API OIDNDevice oidnNewDeviceByLUID(const void* luid);

// Creates a device from a physical device specified by its PCI address.
OIDN_API OIDNDevice oidnNewDeviceByPCIAddress(int pciDomain, int pciBus, int pciDevice,
                                              int pciFunction);

#if defined(__cplusplus)
// Creates a device from the specified list of SYCL queues.
// The queues should belong to different SYCL sub-devices (Xe Stack/Tile) of the same SYCL
// root-device (GPU).
OIDN_API OIDNDevice oidnNewSYCLDevice(const sycl::queue* queues, int numQueues);
#endif

// Creates a device from the specified pairs of CUDA device IDs and streams (null stream
// corresponds to the default stream). Currently only one device ID/stream is supported.
OIDN_API OIDNDevice oidnNewCUDADevice(const int* deviceIDs, const cudaStream_t* streams,
                                      int numPairs);

// Creates a device from the specified pairs of HIP device IDs and streams (null stream
// corresponds to the default stream). Currently only one device ID/stream is supported.
OIDN_API OIDNDevice oidnNewHIPDevice(const int* deviceIDs, const hipStream_t* streams,
                                     int numPairs);

// Creates a device from the specified list of Metal command queues.
// Currently only one queue is supported.
OIDN_API OIDNDevice oidnNewMetalDevice(const MTLCommandQueue_id* commandQueues, int numQueues);

// Creates a device from the specified Direct3D 12 device. Filters can be executed either on an
// internal command queue or by recording them into command lists of the application (see
// oidnExecuteD3D12FilterAsync).
OIDN_API OIDNDevice oidnNewD3D12Device(struct ID3D12Device* device);

// Creates a device from the specified Vulkan device, which must have been created from the physical
// device with Vulkan 1.2 or later and the bufferDeviceAddress feature enabled. The internal queue,
// of a queue family supporting compute, is used only for the internal operations of the device (e.g.
// buffer copies, oidnExecuteFilter), and the application must not access it while it calls functions
// of the device. Filters can be executed either on the internal queue or by recording them into
// command buffers of the application (see oidnExecuteVulkanFilterAsync).
OIDN_API OIDNDevice oidnNewVulkanDevice(struct VkInstance_T* instance,
                                        struct VkPhysicalDevice_T* physicalDevice,
                                        struct VkDevice_T* device,
                                        struct VkQueue_T* internalQueue,
                                        uint32_t internalQueueFamilyIndex);

// Retains the device (increments the reference count).
OIDN_API void oidnRetainDevice(OIDNDevice device);

// Releases the device (decrements the reference count).
OIDN_API void oidnReleaseDevice(OIDNDevice device);

// Sets a boolean parameter of the device.
OIDN_API void oidnSetDeviceBool(OIDNDevice device, const char* name, bool value);

// Sets an integer parameter of the device.
OIDN_API void oidnSetDeviceInt(OIDNDevice device, const char* name, int value);

// Sets an unsigned integer parameter of the device.
OIDN_API void oidnSetDeviceUInt(OIDNDevice device, const char* name, unsigned int value);

// Gets a boolean parameter of the device.
OIDN_API bool oidnGetDeviceBool(OIDNDevice device, const char* name);

// Gets an integer parameter of the device.
OIDN_API int oidnGetDeviceInt(OIDNDevice device, const char* name);

// Gets an unsigned integer parameter of the device.
OIDN_API unsigned int oidnGetDeviceUInt(OIDNDevice device, const char* name);

// Sets the error callback function of the device.
OIDN_API void oidnSetDeviceErrorFunction(OIDNDevice device, OIDNErrorFunction func, void* userPtr);

// Returns the first unqueried error code stored in the device for the current thread, optionally
// also returning a string message (if not null), and clears the stored error. Can be called with
// a null device as well to check for per-thread global errors (e.g. why a device creation or
// physical device query has failed).
OIDN_API OIDNError oidnGetDeviceError(OIDNDevice device, const char** outMessage);

// Commits all previous changes to the device.
// Must be called before first using the device (e.g. creating filters).
OIDN_API void oidnCommitDevice(OIDNDevice device);

// Waits for all asynchronous operations running on the device to complete.
OIDN_API void oidnSyncDevice(OIDNDevice device);

// -------------------------------------------------------------------------------------------------
// Buffer
// -------------------------------------------------------------------------------------------------

// Formats for images and other data stored in buffers
typedef enum
{
  OIDN_FORMAT_UNDEFINED = 0,

  // 32-bit single-precision floating-point scalar and vector formats
  OIDN_FORMAT_FLOAT  = 1,
  OIDN_FORMAT_FLOAT2,
  OIDN_FORMAT_FLOAT3,
  OIDN_FORMAT_FLOAT4,
  OIDN_FORMAT_FLOAT3_ALIGNED, // Float3 aligned to 16 bytes

  // 16-bit half-precision floating-point scalar and vector formats
  OIDN_FORMAT_HALF  = 257,
  OIDN_FORMAT_HALF2,
  OIDN_FORMAT_HALF3,
  OIDN_FORMAT_HALF4,
  OIDN_FORMAT_HALF3_ALIGNED // Half3 aligned to 8 bytes
} OIDNFormat;

// Storage modes for buffers
typedef enum
{
  OIDN_STORAGE_UNDEFINED = 0,

  // stored on the host, accessible by both host and device
  OIDN_STORAGE_HOST      = 1,

  // stored on the device, *not* accessible by the host
  OIDN_STORAGE_DEVICE    = 2,

  // automatically migrated between host and device, accessible by both
  // *not* supported by all devices, "managedMemorySupported" device parameter should be checked
  OIDN_STORAGE_MANAGED   = 3,
} OIDNStorage;

// External memory type flags
typedef enum
{
  OIDN_EXTERNAL_MEMORY_TYPE_FLAG_NONE = 0,

  // opaque POSIX file descriptor handle
  OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD = 1 << 0,

  // file descriptor handle for a Linux dma_buf
  OIDN_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF = 1 << 1,

  // opaque NT handle
  OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32 = 1 << 2,

  // opaque global share (KMT) handle
  OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32_KMT = 1 << 3,

  // NT handle returned by IDXGIResource1::CreateSharedHandle referring to a Direct3D 11 texture
  // resource
  OIDN_EXTERNAL_MEMORY_TYPE_FLAG_D3D11_TEXTURE = 1 << 4,

  // global share (KMT) handle returned by IDXGIResource::GetSharedHandle referring to a Direct3D 11
  // texture resource
  OIDN_EXTERNAL_MEMORY_TYPE_FLAG_D3D11_TEXTURE_KMT = 1 << 5,

  // NT handle returned by IDXGIResource1::CreateSharedHandle referring to a Direct3D 11 resource
  OIDN_EXTERNAL_MEMORY_TYPE_FLAG_D3D11_RESOURCE = 1 << 6,

  // global share (KMT) handle returned by IDXGIResource::GetSharedHandle referring to a Direct3D 11
  // resource
  OIDN_EXTERNAL_MEMORY_TYPE_FLAG_D3D11_RESOURCE_KMT = 1 << 7,

  // NT handle returned by ID3D12Device::CreateSharedHandle referring to a Direct3D 12 heap
  // resource
  OIDN_EXTERNAL_MEMORY_TYPE_FLAG_D3D12_HEAP = 1 << 8,

  // NT handle returned by ID3D12Device::CreateSharedHandle referring to a Direct3D 12 committed
  // resource
  OIDN_EXTERNAL_MEMORY_TYPE_FLAG_D3D12_RESOURCE = 1 << 9,

  // modifier flag indicating that the external memory has dedicated allocation
  // used only in combination with one of handle type flags above
  OIDN_EXTERNAL_MEMORY_TYPE_FLAG_DEDICATED = 1 << 30,
} OIDNExternalMemoryTypeFlag;

typedef OIDNFlags OIDNExternalMemoryTypeFlags;

// Buffer handle
typedef struct OIDNBufferImpl* OIDNBuffer;

// Creates a buffer accessible to both the host and device.
OIDN_API OIDNBuffer oidnNewBuffer(OIDNDevice device, size_t byteSize);

// Creates a buffer with the specified storage mode.
OIDN_API OIDNBuffer oidnNewBufferWithStorage(OIDNDevice device, size_t byteSize, OIDNStorage storage);

// Creates a shared buffer from memory allocated and owned by the user and accessible to the device.
OIDN_API OIDNBuffer oidnNewSharedBuffer(OIDNDevice device, void* devPtr, size_t byteSize);

// Creates a shared buffer by importing external memory from a POSIX file descriptor.
// On success, ownership of the file descriptor is transferred to the device, so the application
// must not close it; on failure (returns NULL), the application retains ownership of it.
OIDN_API OIDNBuffer oidnNewSharedBufferFromFD(OIDNDevice device,
                                              OIDNExternalMemoryTypeFlags fdType,
                                              int fd, size_t byteSize);

// Creates a shared buffer by importing external memory from a Win32 handle.
// Ownership of the handle is not transferred to the device, so the application must release it.
OIDN_API OIDNBuffer oidnNewSharedBufferFromWin32Handle(OIDNDevice device,
                                                       OIDNExternalMemoryTypeFlags handleType,
                                                       void* handle, const void* name, size_t byteSize);

// Creates a shared buffer from a Metal buffer.
// Only buffers with shared or private storage and hazard tracking are supported.
OIDN_API OIDNBuffer oidnNewSharedBufferFromMetal(OIDNDevice device, MTLBuffer_id buffer);

// Creates a shared buffer from a Direct3D 12 buffer resource of the device, which must allow
// unordered access. The resource must be in the D3D12_RESOURCE_STATE_UNORDERED_ACCESS state whenever
// it is accessed by the device.
OIDN_API OIDNBuffer oidnNewSharedBufferFromD3D12(OIDNDevice device, struct ID3D12Resource* resource);

// Creates a shared buffer from the first byteSize bytes of a Vulkan buffer of the device, which must
// have been created with the shader device address, transfer source, and transfer destination usages,
// and must be bound to memory allocated with the device address flag. A buffer with exclusive sharing
// mode must be owned by the queue family executing the commands of the device that access it.
OIDN_API OIDNBuffer oidnNewSharedBufferFromVulkan(OIDNDevice device, struct VkBuffer_T* buffer,
                                                  size_t byteSize);

// Gets the size of the buffer in bytes.
OIDN_API size_t oidnGetBufferSize(OIDNBuffer buffer);

// Gets the storage mode of the buffer.
OIDN_API OIDNStorage oidnGetBufferStorage(OIDNBuffer buffer);

// Gets a pointer to the buffer data, which is accessible to the device but not necessarily to
// the host as well, depending on the storage mode. Null pointer may be returned if the buffer
// is empty or getting a pointer to data with device storage is not supported by the device.
OIDN_API void* oidnGetBufferData(OIDNBuffer buffer);

// Copies data from a range of the buffer to host memory.
OIDN_API void oidnReadBuffer(OIDNBuffer buffer, size_t byteOffset, size_t byteSize, void* dstHostPtr);

// Copies data from a range of the buffer to host memory asynchronously.
OIDN_API void oidnReadBufferAsync(OIDNBuffer buffer,
                                  size_t byteOffset, size_t byteSize, void* dstHostPtr);

// Copies data to a range of the buffer from host memory.
OIDN_API void oidnWriteBuffer(OIDNBuffer buffer,
                              size_t byteOffset, size_t byteSize, const void* srcHostPtr);

// Copies data to a range of the buffer from host memory asynchronously.
OIDN_API void oidnWriteBufferAsync(OIDNBuffer buffer,
                                   size_t byteOffset, size_t byteSize, const void* srcHostPtr);

// Retains the buffer (increments the reference count).
OIDN_API void oidnRetainBuffer(OIDNBuffer buffer);

// Releases the buffer (decrements the reference count).
OIDN_API void oidnReleaseBuffer(OIDNBuffer buffer);

// -------------------------------------------------------------------------------------------------
// Texture
// -------------------------------------------------------------------------------------------------

// Texture handle
typedef struct OIDNTextureImpl* OIDNTexture;

// Formats of textures imported from external memory, whose channels are stored in R, G, B, A order
// starting at the lowest address (or bit for packed formats), and are converted to and from 32-bit
// floating-point by the device
typedef enum
{
  OIDN_TEXTURE_FORMAT_UNDEFINED = 0,

  // 32-bit floating-point formats
  OIDN_TEXTURE_FORMAT_R32_FLOAT = 1,
  OIDN_TEXTURE_FORMAT_RG32_FLOAT,
  OIDN_TEXTURE_FORMAT_RGBA32_FLOAT,

  // 16-bit floating-point formats
  OIDN_TEXTURE_FORMAT_R16_FLOAT,
  OIDN_TEXTURE_FORMAT_RG16_FLOAT,
  OIDN_TEXTURE_FORMAT_RGBA16_FLOAT,

  // 16-bit unsigned and signed normalized formats
  OIDN_TEXTURE_FORMAT_R16_UNORM,
  OIDN_TEXTURE_FORMAT_RG16_UNORM,
  OIDN_TEXTURE_FORMAT_RGBA16_UNORM,
  OIDN_TEXTURE_FORMAT_R16_SNORM,
  OIDN_TEXTURE_FORMAT_RG16_SNORM,
  OIDN_TEXTURE_FORMAT_RGBA16_SNORM,

  // 8-bit unsigned and signed normalized formats
  OIDN_TEXTURE_FORMAT_R8_UNORM,
  OIDN_TEXTURE_FORMAT_RG8_UNORM,
  OIDN_TEXTURE_FORMAT_RGBA8_UNORM,
  OIDN_TEXTURE_FORMAT_R8_SNORM,
  OIDN_TEXTURE_FORMAT_RG8_SNORM,
  OIDN_TEXTURE_FORMAT_RGBA8_SNORM,

  // 32-bit packed unsigned normalized format with 10-bit R, G, B and 2-bit A channels
  OIDN_TEXTURE_FORMAT_RGB10A2_UNORM,
} OIDNTextureFormat;

// Creates a shared texture from the first numChannels channels (all channels if 0) of the first mip
// level of a 2D Direct3D 12 texture resource of the device. Filters read the texture in the
// D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE state and write it in the
// D3D12_RESOURCE_STATE_UNORDERED_ACCESS state, which requires a resource allowing unordered access.
// Writing sets the channels of the texture beyond numChannels to zero, except alpha, which is set to one.
OIDN_API OIDNTexture oidnNewSharedTextureFromD3D12(OIDNDevice device, struct ID3D12Resource* resource,
                                                   int numChannels);

// Creates a shared texture from the first numChannels channels (all channels if 0) of a view of a 2D
// Vulkan image with optimal tiling of the device. The view must be a 2D view of one mip level and array
// layer of the image with the specified format (a VkFormat) and size. Filters read the texture in the
// VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL layout, which requires the sampled usage, and write it in the
// VK_IMAGE_LAYOUT_GENERAL layout, which requires the storage usage. An image with exclusive sharing mode
// must be owned by the queue family executing the commands of the device that access it. Writing sets
// the channels of the texture beyond numChannels to zero, except alpha, which is set to one. The image
// and view must remain valid while commands of the device using the texture are recorded or executed.
OIDN_API OIDNTexture oidnNewSharedTextureFromVulkan(OIDNDevice device, struct VkImageView_T* imageView,
                                                    struct VkImage_T* image, int format,
                                                    size_t width, size_t height, int numChannels);

// Creates a shared texture by importing external memory from a Win32 handle (or name) of a 2D texture
// with optimal tiling and the specified format and size, which must be the only resource of the memory.
// The first numChannels channels (all channels if 0) are used. Writing sets the channels of the
// texture beyond numChannels to zero, except alpha, which is set to one. Ownership of the handle is
// not transferred to the device, so the application must release it.
OIDN_API OIDNTexture oidnNewSharedTextureFromWin32Handle(OIDNDevice device,
                                                         OIDNExternalMemoryTypeFlags handleType,
                                                         void* handle, const void* name,
                                                         OIDNTextureFormat format,
                                                         size_t width, size_t height, int numChannels);

// Retains the texture (increments the reference count).
OIDN_API void oidnRetainTexture(OIDNTexture texture);

// Releases the texture (decrements the reference count).
OIDN_API void oidnReleaseTexture(OIDNTexture texture);

// -------------------------------------------------------------------------------------------------
// Semaphore
// -------------------------------------------------------------------------------------------------

// External semaphore type flags
typedef enum
{
  OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_NONE = 0,

  // opaque POSIX file descriptor handle
  OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_OPAQUE_FD = 1 << 0,

  // opaque NT handle
  OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_OPAQUE_WIN32 = 1 << 1,

  // opaque global share (KMT) handle
  OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_OPAQUE_WIN32_KMT = 1 << 2,

  // NT handle referencing a Direct3D 11 fence object
  OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_D3D11_FENCE = 1 << 3,

  // NT handle referencing a Direct3D 12 fence object
  OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_D3D12_FENCE = 1 << 4,

  // NT handle referencing a Direct3D 11 keyed mutex object
  OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_KEYED_MUTEX = 1 << 5,

  // global share (KMT) handle referencing a Direct3D 11 keyed mutex object
  OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_KEYED_MUTEX_KMT = 1 << 6,

  // POSIX file descriptor referencing a timeline semaphore
  OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_TIMELINE_SEMAPHORE_FD = 1 << 7,

  // NT handle referencing a timeline semaphore
  OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_TIMELINE_SEMAPHORE_WIN32 = 1 << 8,
} OIDNExternalSemaphoreTypeFlag;

typedef OIDNFlags OIDNExternalSemaphoreTypeFlags;

// Semaphore handle
typedef struct OIDNSemaphoreImpl* OIDNSemaphore;

// Creates a shared semaphore by importing an external semaphore from a POSIX file descriptor.
// On success, ownership of the file descriptor is transferred to the device, so the application
// must not close it; on failure (returns NULL), the application retains ownership of it.
OIDN_API OIDNSemaphore oidnNewSharedSemaphoreFromFD(OIDNDevice device,
                                                    OIDNExternalSemaphoreTypeFlags fdType,
                                                    int fd);

// Creates a shared semaphore by importing an external semaphore from a Win32 handle.
// Ownership of the handle is not transferred to the device, so the application must release it.
OIDN_API OIDNSemaphore oidnNewSharedSemaphoreFromWin32Handle(OIDNDevice device,
                                                             OIDNExternalSemaphoreTypeFlags handleType,
                                                             void* handle, const void* name);

// Signals semaphores using optionally specified values/keys (required only for certain semaphore
// types, otherwise may be null) asynchronously.
OIDN_API void oidnSignalSemaphoresAsync(OIDNDevice device,
                                        const OIDNSemaphore* semaphores,
                                        const uint64_t* values,
                                        int numSemaphores);

// Waits on semaphores using optionally specified values/keys and timeouts in milliseconds (required
// only for certain semaphore types, otherwise may be null) asynchronously.
OIDN_API void oidnWaitSemaphoresAsync(OIDNDevice device,
                                      const OIDNSemaphore* semaphores,
                                      const uint64_t* values,
                                      const uint32_t* timeoutsMs,
                                      int numSemaphores);

// Retains the semaphore (increments the reference count).
OIDN_API void oidnRetainSemaphore(OIDNSemaphore semaphore);

// Releases the semaphore (decrements the reference count).
OIDN_API void oidnReleaseSemaphore(OIDNSemaphore semaphore);

// -------------------------------------------------------------------------------------------------
// Filter
// -------------------------------------------------------------------------------------------------

/*
// Filter quality/performance modes
typedef enum
{
  OIDN_QUALITY_DEFAULT  = 0, // default quality

  OIDN_QUALITY_FAST     = 4, // high performance (for interactive/real-time preview rendering)
  OIDN_QUALITY_BALANCED = 5, // balanced quality/performance (for interactive/real-time rendering)
  OIDN_QUALITY_HIGH     = 6, // high quality (for final-frame rendering)
} OIDNQuality;
*/

// Progress monitor callback function
typedef bool (*OIDNProgressMonitorFunction)(void* userPtr, double n);

// Filter handle
typedef struct OIDNFilterImpl* OIDNFilter;

// Creates a filter of the specified type (e.g. "RTViewportSpatialDenoise").
OIDN_API OIDNFilter oidnNewFilter(OIDNDevice device, const char* type);

// Retains the filter (increments the reference count).
OIDN_API void oidnRetainFilter(OIDNFilter filter);

// Releases the filter (decrements the reference count).
OIDN_API void oidnReleaseFilter(OIDNFilter filter);

// Sets an image parameter of the filter with data stored in a buffer.
// If pixelByteStride and/or rowByteStride are zero, these will be computed automatically.
OIDN_API void oidnSetFilterImage(OIDNFilter filter, const char* name,
                                 OIDNBuffer buffer, OIDNFormat format,
                                 size_t width, size_t height,
                                 size_t byteOffset,
                                 size_t pixelByteStride, size_t rowByteStride);

// Sets an image parameter of the filter with data owned by the user and accessible to the device.
// If pixelByteStride and/or rowByteStride are zero, these will be computed automatically.
OIDN_API void oidnSetSharedFilterImage(OIDNFilter filter, const char* name,
                                       void* devPtr, OIDNFormat format,
                                       size_t width, size_t height,
                                       size_t byteOffset,
                                       size_t pixelByteStride, size_t rowByteStride);

// Sets an image parameter of the filter with data stored in a region of a texture, specified by the
// position of its top-left pixel and its size in pixels. If width and/or height are zero, the region
// extends to the right and/or bottom edge of the texture. The image parameters of a filter must be
// either all textures or all buffers/pointers.
OIDN_API void oidnSetFilterTexture(OIDNFilter filter, const char* name, OIDNTexture texture,
                                   size_t x, size_t y, size_t width, size_t height);

// Sets an opaque data parameter of the filter owned by the user and accessible to the host.
OIDN_API void oidnSetSharedFilterData(OIDNFilter filter, const char* name,
                                      void* hostPtr, size_t byteSize);

// Notifies the filter that the contents of an opaque data parameter has been changed.
OIDN_API void oidnUpdateFilterData(OIDNFilter filter, const char* name);

// Sets a boolean parameter of the filter.
OIDN_API void oidnSetFilterBool(OIDNFilter filter, const char* name, bool value);

// Gets a boolean parameter of the filter.
OIDN_API bool oidnGetFilterBool(OIDNFilter filter, const char* name);

// Sets an integer parameter of the filter.
OIDN_API void oidnSetFilterInt(OIDNFilter filter, const char* name, int value);

// Gets an integer parameter of the filter.
OIDN_API int oidnGetFilterInt(OIDNFilter filter, const char* name);

// Sets a float parameter of the filter.
OIDN_API void oidnSetFilterFloat(OIDNFilter filter, const char* name, float value);

// Gets a float parameter of the filter.
OIDN_API float oidnGetFilterFloat(OIDNFilter filter, const char* name);

// Sets a 2D float vector parameter of the filter (e.g. the jitter offset).
OIDN_API void oidnSetFilterFloat2(OIDNFilter filter, const char* name, float x, float y);

// Gets a 2D float vector parameter of the filter.
OIDN_API void oidnGetFilterFloat2(OIDNFilter filter, const char* name, float* x, float* y);

// Unsets a parameter of the filter that was previously set: an image, opaque data, or another
// parameter that has no default value (e.g. "exposure").
OIDN_API void oidnUnsetFilterParam(OIDNFilter filter, const char* name);

// Sets the progress monitor callback function of the filter.
OIDN_API void oidnSetFilterProgressMonitorFunction(OIDNFilter filter,
                                                   OIDNProgressMonitorFunction func, void* userPtr);

// Commits all previous changes to the filter.
// Must be called before first executing the filter.
OIDN_API void oidnCommitFilter(OIDNFilter filter);

// Executes the filter.
OIDN_API void oidnExecuteFilter(OIDNFilter filter);

// Executes the filter asynchronously.
OIDN_API void oidnExecuteFilterAsync(OIDNFilter filter);

#if defined(__cplusplus)
// Executes the filter of a SYCL device using the specified dependent events asynchronously, and
// optionally returns an event for completion.
OIDN_API void oidnExecuteSYCLFilterAsync(OIDNFilter filter,
                                         const sycl::event* depEvents, int numDepEvents,
                                         sycl::event* doneEvent);
#endif

// Records the execution of the filter of a Direct3D 12 device into the specified open direct or
// compute command list, without blocking. The filter is executed when the application executes the
// command list. Requirements:
// - Command lists with recorded filters must be executed in the order they were recorded in, and
//   before the device is synchronized (e.g. oidnSyncDevice) or any object used by them is released.
// - The accesses of the filter to the buffers of its images are not synchronized with the other
//   commands, so the application must insert barriers (e.g. UAV barriers) before and after the
//   filter where its commands access these buffers. Textures must be transitioned to the states
//   required by oidnNewSharedTextureFromD3D12 before the filter.
// - The pipeline state, compute root signature, compute root arguments and descriptor heaps of the
//   command list are modified, so the application must set them again before recording further
//   commands that use them.
OIDN_API void oidnExecuteD3D12FilterAsync(OIDNFilter filter, struct ID3D12GraphicsCommandList* commandList);

// Records the execution of the filter of a Vulkan device into the specified command buffer of a queue
// family supporting compute, which must be in the recording state, without blocking. The filter is
// executed when the application submits the command buffer. Requirements:
// - Command buffers with recorded filters must be submitted once, in the order they were recorded in,
//   and executed before the device is synchronized (e.g. oidnSyncDevice) or any object used by them
//   is released.
// - The accesses of the filter to the buffers of its images are not synchronized with the other
//   commands, so the application must insert barriers before and after the filter where its commands
//   access these buffers. The filter accesses them in the compute shader stage. Textures must be in the
//   layouts required by oidnNewSharedTextureFromVulkan during the filter.
// - The bound compute pipeline, descriptor sets and push constants of the command buffer are
//   modified, so the application must bind them again before recording further commands that use
//   them.
OIDN_API void oidnExecuteVulkanFilterAsync(OIDNFilter filter, struct VkCommandBuffer_T* commandBuffer);

OIDN_API_NAMESPACE_END
