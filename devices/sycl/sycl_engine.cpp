// Copyright 2021 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "sycl_engine.h"
#include "sycl_ops.h"
#include "sycl_external_buffer.h"
#include "sycl_external_semaphore.h"

OIDN_NAMESPACE_BEGIN

  SYCLEngine::SYCLEngine(SYCLDevice* device,
                         const sycl::queue& syclQueue,
                         bool ownsQueue)
    : device(device),
      syclQueue(syclQueue)
  {
    auto syclDevice = syclQueue.get_device();

    if (syclDevice.get_platform().get_backend() == sycl::backend::ext_oneapi_level_zero)
      zeDevice = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(syclDevice);

    maxWorkGroupSize = syclDevice.get_info<sycl::info::device::max_work_group_size>();

    // Schedule the EU threads of the kernels oldest-first: the default, stall-based round-robin, makes
    // the convolutions up to ~7% slower on Xe2. The driver applies the scheduling policy of a kernel to
    // the kernels without a hint submitted after it, so the hint is used only on a queue created by
    // OIDN, not to change the scheduling of the application's kernels on its own queue. Only the
    // extension is checked, since the driver reports no supported hints in the device properties on
    // Xe2, although it applies them.
    if (zeDevice && ownsQueue)
    {
      ze_driver_handle_t zeDriver = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(syclDevice.get_platform());
      uint32_t numExtensions = 0;
      if (zeDriverGetExtensionProperties(zeDriver, &numExtensions, nullptr) == ZE_RESULT_SUCCESS)
      {
        std::vector<ze_driver_extension_properties_t> extensions(numExtensions);
        if (zeDriverGetExtensionProperties(zeDriver, &numExtensions, extensions.data()) == ZE_RESULT_SUCCESS)
        {
          for (const auto& extension : extensions)
          {
            if (strcmp(extension.name, ZE_KERNEL_SCHEDULING_HINTS_EXP_NAME) == 0)
              schedulingHint = ZE_SCHEDULING_HINT_EXP_FLAG_OLDEST_FIRST;
          }
        }
      }
    }

    if (device->isVerbose(2))
      std::cout << "  Scheduling: " << (schedulingHint ? "oldest-first" : "driver default") << std::endl;
  }

  void SYCLEngine::setSchedulingHint(const sycl::kernel& kernel)
  {
    ze_kernel_handle_t zeKernel = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(kernel);
    ze_scheduling_hint_exp_desc_t hintDesc{ZE_STRUCTURE_TYPE_SCHEDULING_HINT_EXP_DESC};
    hintDesc.flags = schedulingHint;
    zeKernelSchedulingHintExp(zeKernel, &hintDesc); // only a hint, the kernel works without it
  }

  Ref<Buffer> SYCLEngine::newExternalBuffer(ExternalMemoryTypeFlags fdType,
                                            int fd, size_t byteSize)
  {
    return makeRef<SYCLExternalBuffer>(this, fdType, fd, byteSize);
  }

  Ref<Buffer> SYCLEngine::newExternalBuffer(ExternalMemoryTypeFlags handleType,
                                            void* handle, const void* name, size_t byteSize)
  {
    return makeRef<SYCLExternalBuffer>(this, handleType, handle, name, byteSize);
  }

  Ref<Texture> SYCLEngine::newExternalTexture(ExternalMemoryTypeFlags handleType, void* handle, const void* name,
                                              TextureFormat format, size_t W, size_t H, int C)
  {
    return makeRef<SYCLTexture>(this, handleType, handle, name, format, W, H, C);
  }

  Ref<Semaphore> SYCLEngine::newExternalSemaphore(ExternalSemaphoreTypeFlags fdType, int fd)
  {
    return makeRef<SYCLExternalSemaphore>(this, fdType, fd);
  }

  Ref<Semaphore> SYCLEngine::newExternalSemaphore(ExternalSemaphoreTypeFlags handleType,
                                                   void* handle, const void* name)
  {
    return makeRef<SYCLExternalSemaphore>(this, handleType, handle, name);
  }

  void SYCLEngine::submitSignalSemaphores(Semaphore* const* semaphores,
                                          const uint64_t* values,
                                          int numSemaphores)
  {
    if (numSemaphores < 0)
      throw Exception(Error::InvalidArgument, "number of semaphores is negative");
    if (numSemaphores == 0)
      return;
    if (semaphores == nullptr)
      throw Exception(Error::InvalidArgument, "semaphores pointer is null");

    auto depEvents = getDepEvents();
    std::vector<sycl::event> signalEvents;
    signalEvents.reserve(numSemaphores);

    for (int i = 0; i < numSemaphores; ++i)
    {
      if (semaphores[i] == nullptr)
        throw Exception(Error::InvalidArgument, "semaphore is null");
      if (semaphores[i]->getDevice() != getDevice())
        throw Exception(Error::InvalidArgument, "semaphore was created on a different device");

      SYCLExternalSemaphore* syclSem = reinterpret_cast<SYCLExternalSemaphore*>(semaphores[i]);
      sycl::event event;
      if (values != nullptr)
        event = syclQueue.ext_oneapi_signal_external_semaphore(syclSem->getHandle(), values[i], depEvents);
      else
        event = syclQueue.ext_oneapi_signal_external_semaphore(syclSem->getHandle(), depEvents);

      signalEvents.push_back(event);
    }

    if (numSemaphores == 1)
    {
      lastEvent = signalEvents[0];
    }
    else
    {
      lastEvent = syclQueue.submit([&](sycl::handler& cgh) {
        cgh.depends_on(signalEvents);
        cgh.single_task([](){});
      });
    }
  }

  void SYCLEngine::submitWaitSemaphores(Semaphore* const* semaphores,
                                        const uint64_t* values,
                                        const uint32_t* /*timeoutsMs*/,
                                        int numSemaphores)
  {
    if (numSemaphores < 0)
      throw Exception(Error::InvalidArgument, "number of semaphores is negative");
    if (numSemaphores == 0)
      return;
    if (semaphores == nullptr)
      throw Exception(Error::InvalidArgument, "semaphores pointer is null");

    auto depEvents = getDepEvents();
    std::vector<sycl::event> waitEvents;
    waitEvents.reserve(numSemaphores);

    for (int i = 0; i < numSemaphores; ++i)
    {
      if (semaphores[i] == nullptr)
        throw Exception(Error::InvalidArgument, "semaphore is null");
      if (semaphores[i]->getDevice() != getDevice())
        throw Exception(Error::InvalidArgument, "semaphore was created on a different device");

      SYCLExternalSemaphore* syclSem = reinterpret_cast<SYCLExternalSemaphore*>(semaphores[i]);
      sycl::event event;
      if (values != nullptr)
        event = syclQueue.ext_oneapi_wait_external_semaphore(syclSem->getHandle(), values[i], depEvents);
      else
        event = syclQueue.ext_oneapi_wait_external_semaphore(syclSem->getHandle(), depEvents);

      waitEvents.push_back(event);
    }

    if (numSemaphores == 1)
    {
      lastEvent = waitEvents[0];
    }
    else
    {
      lastEvent = syclQueue.submit([&](sycl::handler& cgh) {
        cgh.depends_on(waitEvents);
        cgh.single_task([](){});
      });
    }
  }

  Ref<ConvBlock> SYCLEngine::newConvBlock(const ConvBlockDesc& desc)
  {
    switch (device->getArchCodepath())
    {
    case SYCLArchCodepath::XeHPG:
      return xehpg::newSYCLConvBlock(this, desc);
    case SYCLArchCodepath::XeHPC:
    #if defined(__linux__)
      return xehpc::newSYCLConvBlock(this, desc);
    #else
      throw std::logic_error("operation is not implemented");
    #endif
    case SYCLArchCodepath::Xe2:
      return xe2::newSYCLConvBlock(this, desc);
    }
  }

  Ref<Autoexposure> SYCLEngine::newAutoexposure(const ImageDesc& srcDesc)
  {
    switch (device->getArchCodepath())
    {
    case SYCLArchCodepath::XeHPG:
      return xehpg::newSYCLAutoexposure(this, srcDesc);
    case SYCLArchCodepath::XeHPC:
    #if defined(__linux__)
      return xehpc::newSYCLAutoexposure(this, srcDesc);
    #else
      throw std::logic_error("autoexposure operation is not implemented");
    #endif
    case SYCLArchCodepath::Xe2:
      return xe2::newSYCLAutoexposure(this, srcDesc);
    }
  }

  Ref<InputEmbed> SYCLEngine::newInputEmbed(const InputEmbedDesc& desc)
  {
    switch (device->getArchCodepath())
    {
    case SYCLArchCodepath::XeHPG:
      return xehpg::newSYCLInputEmbed(this, desc);
    case SYCLArchCodepath::XeHPC:
    #if defined(__linux__)
      return xehpc::newSYCLInputEmbed(this, desc);
    #else
      throw std::logic_error("operation is not implemented");
    #endif
    case SYCLArchCodepath::Xe2:
      return xe2::newSYCLInputEmbed(this, desc);
    }
  }

  Ref<InputPyramid> SYCLEngine::newInputPyramid(const InputPyramidDesc& desc)
  {
    switch (device->getArchCodepath())
    {
    case SYCLArchCodepath::XeHPG:
      return xehpg::newSYCLInputPyramid(this, desc);
    case SYCLArchCodepath::XeHPC:
    #if defined(__linux__)
      return xehpc::newSYCLInputPyramid(this, desc);
    #else
      throw std::logic_error("operation is not implemented");
    #endif
    case SYCLArchCodepath::Xe2:
      return xe2::newSYCLInputPyramid(this, desc);
    }
  }

  Ref<OutputFilter> SYCLEngine::newOutputFilter(const OutputFilterDesc& desc)
  {
    switch (device->getArchCodepath())
    {
    case SYCLArchCodepath::XeHPG:
      return xehpg::newSYCLOutputFilter(this, desc);
    case SYCLArchCodepath::XeHPC:
    #if defined(__linux__)
      return xehpc::newSYCLOutputFilter(this, desc);
    #else
      throw std::logic_error("operation is not implemented");
    #endif
    case SYCLArchCodepath::Xe2:
      return xe2::newSYCLOutputFilter(this, desc);
    }
  }

  Ref<Disocclusion> SYCLEngine::newDisocclusion(const DisocclusionDesc& desc)
  {
    switch (device->getArchCodepath())
    {
    case SYCLArchCodepath::XeHPG:
      return xehpg::newSYCLDisocclusion(this, desc);
    case SYCLArchCodepath::XeHPC:
    #if defined(__linux__)
      return xehpc::newSYCLDisocclusion(this, desc);
    #else
      throw std::logic_error("operation is not implemented");
    #endif
    case SYCLArchCodepath::Xe2:
      return xe2::newSYCLDisocclusion(this, desc);
    }
  }

  Ref<ImageCopy> SYCLEngine::newImageCopy()
  {
    switch (device->getArchCodepath())
    {
    case SYCLArchCodepath::XeHPG:
      return xehpg::newSYCLImageCopy(this);
    case SYCLArchCodepath::XeHPC:
    #if defined(__linux__)
      return xehpc::newSYCLImageCopy(this);
    #else
      throw std::logic_error("operation is not implemented");
    #endif
    case SYCLArchCodepath::Xe2:
      return xe2::newSYCLImageCopy(this);
    }
  }

  void* SYCLEngine::usmAlloc(size_t byteSize, Storage storage)
  {
    if (byteSize == 0)
      return nullptr;

    void* ptr = nullptr;

    switch (storage)
    {
    case Storage::Host:
      ptr = sycl::aligned_alloc_host(memoryAlignment,
                                     byteSize,
                                     syclQueue.get_context());
      break;

    case Storage::Device:
      ptr = sycl::aligned_alloc_device(memoryAlignment,
                                       byteSize,
                                       syclQueue.get_device(),
                                       syclQueue.get_context());
      break;

    case Storage::Managed:
      ptr = sycl::aligned_alloc_shared(memoryAlignment,
                                       byteSize,
                                       syclQueue.get_device(),
                                       syclQueue.get_context());
      break;

    default:
      throw Exception(Error::InvalidArgument, "invalid storage mode");
    }

    if (ptr == nullptr && byteSize > 0)
      throw std::bad_alloc();

    return ptr;
  }

  void SYCLEngine::usmFree(void* ptr, Storage storage)
  {
    if (ptr != nullptr)
      sycl::free(ptr, syclQueue.get_context());
  }

  void SYCLEngine::usmCopy(void* dstPtr, const void* srcPtr, size_t byteSize)
  {
    submitUSMCopy(dstPtr, srcPtr, byteSize);
    wait();
  }

  void SYCLEngine::submitUSMCopy(void* dstPtr, const void* srcPtr, size_t byteSize)
  {
    lastEvent = syclQueue.memcpy(dstPtr, srcPtr, byteSize, getDepEvents());
  }

  void SYCLEngine::submitMemset(void* ptr, int value, size_t byteSize)
  {
    lastEvent = syclQueue.memset(ptr, value, byteSize, getDepEvents());
  }

  void SYCLEngine::submitHostFunc(std::function<void()>&& f, const Ref<CancellationToken>& ct)
  {
    lastEvent = syclQueue.submit([&](sycl::handler& cgh) {
      cgh.depends_on(getDepEvents()),
      cgh.host_task(f);
    });
  }

  void SYCLEngine::submitBarrier()
  {
    lastEvent = syclQueue.submit([&](sycl::handler& cgh) {
      cgh.depends_on(getDepEvents()),
      //cgh.ext_oneapi_barrier(); // FIXME: hangs, workaround: SYCL_PI_LEVEL_ZERO_USE_MULTIPLE_COMMANDLIST_BARRIERS=0
      cgh.single_task([](){});    // FIXME: should switch to ext_oneapi_barrier when it gets fixed
    });
  }

  void SYCLEngine::wait()
  {
    if (lastEvent)
    {
      lastEvent.value().wait_and_throw();
      lastEvent.reset();
    }
  }

OIDN_NAMESPACE_END
