// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common/common.h"
#include "ref.h"
#include "exception.h"
#include "verbose.h"
#include "thread.h"
#include "tensor_layout.h"
#include "data.h"
#include <functional>

OIDN_NAMESPACE_BEGIN

  class Subdevice;
  class Engine;
  class Buffer;
  class Texture;
  class Semaphore;
  class Filter;

  class PhysicalDevice : public RefCount
  {
  public:
    DeviceType type = DeviceType::Default;
    int score = -1; // higher score *probably* means faster device

    std::string name = "Unknown";

    bool uuidSupported = false;
    UUID uuid{};

    bool luidSupported = false;
    LUID luid{};
    uint32_t nodeMask = 0;

    bool pciAddressSupported = false;
    int pciDomain   = 0;
    int pciBus      = 0;
    int pciDevice   = 0;
    int pciFunction = 0;

    PhysicalDevice(DeviceType type, int score) : type(type), score(score) {}

    virtual int getInt(const std::string& name) const;
    virtual const char* getString(const std::string& name) const;
    virtual Data getData(const std::string& name) const;
  };

  // The native tensor and weight format a device runs convolutions of one weight precision in,
  // returned by Device::getTensorTraits(). A device has one of these per supported precision.
  struct DeviceTensorTraits
  {
    DataType     actDataType    = DataType::Undefined; // activation data type
    DataType     weightDataType = DataType::Undefined; // Undefined = the precision is unsupported
    // FP32 when quantized (like the scales), else whatever the device's float convs take,
    // which is the activation type on CUDA/HIP/AMX but FP32 on the other CPU paths
    DataType     biasDataType   = DataType::Undefined;
    TensorLayout actLayout      = TensorLayout::Undefined;
    TensorLayout weightLayout   = TensorLayout::Undefined;
    int          BC             = 0; // block channels: the granularity tensors are padded to

    bool isSupported() const { return weightDataType != DataType::Undefined; }

    bool isQuantized() const { return weightDataType == DataType::Int8; }
  };

  class Device : public RefCount, public Verbose
  {
  public:
    Device();

    static void setError(Device* device, Error code, const std::string& message);
    static Error getError(Device* device, const char** outMessage);

    void setAsyncError(Error code, const std::string& message);
    void setErrorFunction(ErrorFunction func, void* userPtr);

    // Some devices (e.g. CUDA, HIP) need to change some per-thread state, which must be later restored
    // Most device calls must be between enter() and leave() calls
    virtual void enter() {}
    virtual void leave() {}

    virtual DeviceType getType() const = 0;

    virtual int getInt(const std::string& name);
    virtual void setInt(const std::string& name, int value);

    bool isCommitted() const { return committed; }
    void checkCommitted();
    void commit();

    // User-owned buffer
    Ref<Buffer> newUserBuffer(size_t byteSize, Storage storage);
    Ref<Buffer> newUserBuffer(void* ptr, size_t byteSize);
    Ref<Buffer> newNativeUserBuffer(void* handle);
    Ref<Buffer> newNativeUserBuffer(void* handle, size_t byteSize);

    Ref<Buffer> newExternalUserBuffer(ExternalMemoryTypeFlags fdType,
                                      int fd, size_t byteSize);

    Ref<Buffer> newExternalUserBuffer(ExternalMemoryTypeFlags handleType,
                                      void* handle, const void* name, size_t byteSize);

    // Texture of the graphics API of the device, using the first C channels (all if 0)
    Ref<Texture> newNativeTexture(void* handle, int C);
    Ref<Texture> newNativeTexture(void* viewHandle, void* imageHandle, int format, size_t W, size_t H, int C);
    Ref<Texture> newExternalTexture(ExternalMemoryTypeFlags handleType, void* handle, const void* name,
                                    TextureFormat format, size_t W, size_t H, int C);
    bool isTextureSupported() const { return textureSupported; }

    // Filter
    Ref<Filter> newFilter(const std::string& type);

    // Subdevices
    oidn_inline Device* getDevice() { return this; } // used by the API implementation
    Subdevice* getSubdevice(int i = 0) const { return subdevices[i].get(); }
    int getNumSubdevices() const { return static_cast<int>(subdevices.size()); }
    Engine* getEngine(int i = 0) const;

    oidn_inline std::mutex& getMutex() { return mutex; }

    // Returns the format the device runs convolutions of the given precision in. The precision may
    // be named by either its weight data type (Int8) or its activation data type (UInt8); both
    // select the same format. Either float precision runs in the device's default float format,
    // whatever its width.
    const DeviceTensorTraits& getTensorTraits(DataType dataType) const;

    int getMinTileAlignment() const { return minTileAlignment; }
    virtual bool needWeightAndBiasOnDevice() const { return true; }

    // Memory
    virtual Storage getPtrStorage(const void* ptr) { return Storage::Undefined; }
    bool isSystemMemorySupported()  const { return systemMemorySupported; }
    bool isManagedMemorySupported() const { return managedMemorySupported; }
    ExternalMemoryTypeFlags getExternalMemoryTypes() const { return externalMemoryTypes; }
    void trimScratch();

    bool isProgressMonitorSupported() const { return progressMonitorSupported; }

    // Semaphore
    Ref<Semaphore> newExternalSemaphore(ExternalSemaphoreTypeFlags fdType, int fd);
    Ref<Semaphore> newExternalSemaphore(ExternalSemaphoreTypeFlags handleType,
                                        void* handle, const void* name);

    void submitSignalSemaphores(Semaphore* const* semaphores,
                                const uint64_t* values,
                                int numSemaphores);

    void submitWaitSemaphores(Semaphore* const* semaphores,
                              const uint64_t* values,
                              const uint32_t* timeoutsMs,
                              int numSemaphores);

    ExternalSemaphoreTypeFlags getExternalSemaphoreTypes() const { return externalSemaphoreTypes; }

    // Executes operations on the device, making sure to wait/flush and release temporary
    // allocations (e.g. from ObjC) at the end, even if an exception is thrown
    virtual void execute(std::function<void()>&& f, SyncMode sync = SyncMode::Blocking);

    // Synchronizes all subdevices (does not block)
    virtual void submitBarrier() {}

    // Issues all previously submitted commands (does not block)
    virtual void flush() {}

    // Waits for all previously submitted commands to complete (blocks)
    virtual void wait() = 0;

    // Waits for all previously submitted commands to complete, and throws the first asynchronous
    // error that occured since the previous invocation of this function (blocks)
    void waitAndThrow();

    // Calls waitAndThrow() or flush() depending on the sync mode
    void syncAndThrow(SyncMode sync);

  protected:
    virtual void init() = 0;

    std::vector<std::unique_ptr<Subdevice>> subdevices;

    // Native format of each supported weight precision. Every backend must fill in the float
    // format; the quantized ones stay unsupported unless the backend fills them in too.
    DeviceTensorTraits floatTensorTraits;
    DeviceTensorTraits int8TensorTraits;

    int minTileAlignment = 1; // minimum spatial tile alignment in pixels

    bool systemMemorySupported  = false;
    bool managedMemorySupported = false;
    ExternalMemoryTypeFlags externalMemoryTypes;

    bool textureSupported = false;

    ExternalSemaphoreTypeFlags externalSemaphoreTypes;

    bool progressMonitorSupported = true;

    // State
    bool dirty = true;
    bool committed = false;

  private:
    // Thread-safety
    std::mutex mutex;

    // Error handling
    struct ErrorState
    {
      Error code = Error::None;
      std::string message;
    };

    static thread_local ErrorState globalError;

    ThreadLocal<ErrorState> error;
    ErrorState asyncError;
    std::mutex asyncErrorMutex;

    ErrorFunction errorFunc = nullptr;
    void* errorUserPtr = nullptr;
  };

  // SYCL devices require additional methods exposed for the API implementation
  class SYCLDeviceBase : public Device
  {
  public:
    virtual void setDepEvents(const sycl::event* events, int numEvents) = 0;
    virtual void getDoneEvent(sycl::event& event) = 0;
  };

  // D3D12 devices record the commands submitted between these calls into an application command list
  class D3D12DeviceBase : public Device
  {
  public:
    virtual void beginRecord(ID3D12GraphicsCommandList* commandList) = 0;
    virtual void endRecord() = 0;
  };

  // Vulkan devices record the commands submitted between these calls into an application command buffer
  class VulkanDeviceBase : public Device
  {
  public:
    virtual void beginRecord(VkCommandBuffer_T* commandBuffer) = 0;
    virtual void endRecord() = 0;
  };

OIDN_NAMESPACE_END
