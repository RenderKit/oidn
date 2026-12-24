// Copyright 2021 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/engine.h"
#include "sycl_device.h"
#include "sycl_texture.h"
#include <optional>
#include <typeindex>
#include <unordered_map>

#if __LIBSYCL_MAJOR_VERSION >= 7
  #include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#else
  #include <sycl/ext/intel/experimental/kernel_properties.hpp>
#endif

OIDN_NAMESPACE_BEGIN

  class SYCLEngine : public Engine
  {
    friend class SYCLDevice;

  public:
    // Texture images are supported only on some architectures, see isTextureSupported
    static constexpr bool textureSupported = true;

    // ownsQueue: the queue was created by OIDN, not by the application
    SYCLEngine(SYCLDevice* device,
               const sycl::queue& syclQueue,
               bool ownsQueue);

    Device* getDevice() const override { return device; }
    ze_device_handle_t getZeDevice() const { return zeDevice; }
    sycl::queue getSYCLQueue() const { return syclQueue; }

    // Buffer
    Ref<Buffer> newExternalBuffer(ExternalMemoryTypeFlags fdType,
                                  int fd, size_t byteSize) override;

    Ref<Buffer> newExternalBuffer(ExternalMemoryTypeFlags handleType,
                                  void* handle, const void* name, size_t byteSize) override;

    // Texture
    Ref<Texture> newExternalTexture(ExternalMemoryTypeFlags handleType, void* handle, const void* name,
                                    TextureFormat format, size_t W, size_t H, int C) override;

    // Semaphore
    Ref<Semaphore> newExternalSemaphore(ExternalSemaphoreTypeFlags fdType,
                                        int fd) override;

    Ref<Semaphore> newExternalSemaphore(ExternalSemaphoreTypeFlags handleType,
                                        void* handle, const void* name) override;

    void submitSignalSemaphores(Semaphore* const* semaphores,
                                const uint64_t* values,
                                int numSemaphores) override;

    void submitWaitSemaphores(Semaphore* const* semaphores,
                              const uint64_t* values,
                              const uint32_t* timeoutsMs,
                              int numSemaphores) override;

    // Ops
    Ref<ConvBlock> newConvBlock(const ConvBlockDesc& desc) override;
    Ref<Autoexposure> newAutoexposure(const ImageDesc& srcDesc) override;
    Ref<InputEmbed> newInputEmbed(const InputEmbedDesc& desc) override;
    Ref<InputPyramid> newInputPyramid(const InputPyramidDesc& desc) override;
    Ref<OutputFilter> newOutputFilter(const OutputFilterDesc& desc) override;
    Ref<Disocclusion> newDisocclusion(const DisocclusionDesc& desc) override;
    Ref<ImageCopy> newImageCopy() override;

    // Unified shared memory (USM)
    void* usmAlloc(size_t byteSize, Storage storage) override;
    void usmFree(void* ptr, Storage storage) override;
    void usmCopy(void* dstPtr, const void* srcPtr, size_t byteSize) override;
    void submitUSMCopy(void* dstPtr, const void* srcPtr, size_t byteSize) override;
    void submitMemset(void* ptr, int value, size_t byteSize) override;

    // Enqueues a basic kernel
    template<int N, typename Kernel>
    oidn_inline void submitKernel(WorkDim<N> globalSize, const Kernel& kernel)
    {
      lastEvent = syclQueue.parallel_for<Kernel>(
        globalSize,
        getDepEvents(),
        [=](sycl::item<N> it) { kernel(it); });
    }

    // Enqueues a work-group kernel
    template<int N, typename Kernel>
    oidn_inline void submitKernel(WorkDim<N> numGroups, WorkDim<N> groupSize, const Kernel& kernel,
                                  typename std::enable_if<!HasLocal<Kernel>::value, bool>::type = true)
    {
      lastEvent = syclQueue.parallel_for<Kernel>(
        sycl::nd_range<N>(numGroups * groupSize, groupSize),
        getDepEvents(),
        [=](sycl::nd_item<N> it) { kernel(it); });
    }

    // Enqueues a work-group kernel using shared local memory
    template<int N, typename Kernel, typename Local = typename Kernel::Local>
    oidn_inline void submitKernel(WorkDim<N> numGroups, WorkDim<N> groupSize, const Kernel& kernel)
    {
      lastEvent = syclQueue.parallel_for<Kernel>(
        sycl::nd_range<N>(numGroups * groupSize, groupSize),
        getDepEvents(),
        [=](sycl::nd_item<N> it)
        {
          kernel(it, sycl::ext::oneapi::group_local_memory<Local>(it.get_group()));
        });
    }

    // Enqueues a work-group kernel with explicit subgroup size
    template<int subgroupSize, int N, typename Kernel>
    oidn_inline void submitKernel(WorkDim<N> numGroups, WorkDim<N> groupSize, const Kernel& kernel)
    {
      lastEvent = syclQueue.parallel_for<Kernel>(
        sycl::nd_range<N>(numGroups * groupSize, groupSize),
        getDepEvents(),
      #if defined(SYCL_LANGUAGE_VERSION) && (SYCL_LANGUAGE_VERSION >= 202001)
        [=](sycl::nd_item<N> it) [[sycl::reqd_sub_group_size(subgroupSize)]] { kernel(it); });
      #else
        [=](sycl::nd_item<N> it) [[intel::reqd_sub_group_size(subgroupSize)]] { kernel(it); });
      #endif
    }

    // Enqueues a basic ESIMD kernel
    template<int N, typename Kernel>
    oidn_inline void submitESIMDKernel(WorkDim<N> globalSize, const Kernel& kernel)
    {
      static_assert(!hasTextures<Kernel>, "texture images are not supported by basic kernels");
      const auto& bundle = getKernelBundle<Kernel>();
      lastEvent = syclQueue.submit([&](sycl::handler& cgh)
      {
        cgh.depends_on(getDepEvents());
        cgh.use_kernel_bundle(bundle);
        cgh.parallel_for<Kernel>(sycl::range<N>(globalSize), [=](sycl::item<N> it) SYCL_ESIMD_KERNEL { kernel(it); });
      });
    }

    // Enqueues a work-group ESIMD kernel, whose texture images are bound to image accessors
    template<int N, typename Kernel>
    oidn_inline void submitESIMDKernel(WorkDim<N> numGroups, WorkDim<N> groupSize, const Kernel& kernel)
    {
      if constexpr (hasTextures<Kernel>)
        submitESIMDTextureKernel(numGroups, groupSize, kernel);
      else
      {
        const auto& bundle = getKernelBundle<Kernel>();
        lastEvent = syclQueue.submit([&](sycl::handler& cgh)
        {
          cgh.depends_on(getDepEvents());
          cgh.use_kernel_bundle(bundle);
          cgh.parallel_for<Kernel>(sycl::nd_range<N>(numGroups * groupSize, groupSize),
                                   [=](sycl::nd_item<N> it) SYCL_ESIMD_KERNEL { kernel(it); });
        });
      }
    }

    // Enqueues a work-group ESIMD kernel with large GRF
    template<int N, typename F>
    oidn_inline void submitESIMDKernelWithLargeGRF(WorkDim<N> numGroups, WorkDim<N> groupSize, const F& f)
    {
    #if __LIBSYCL_MAJOR_VERSION >= 7
    #if defined(SYCL_EXT_INTEL_MAXIMUM_REGISTERS)
      // Unlike grf_size, it also applies to ESIMD kernels compiled ahead of time
      sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::maximum_registers<256>};
    #else
      sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    #endif
      if constexpr (hasTextures<F>)
        submitESIMDTextureKernel(numGroups, groupSize, f, props);
      else
      {
        const auto& bundle = getKernelBundle<F>();
        lastEvent = syclQueue.submit([&](sycl::handler& cgh)
        {
          cgh.depends_on(getDepEvents());
          cgh.use_kernel_bundle(bundle);
          cgh.parallel_for<F>(sycl::nd_range<N>(numGroups * groupSize, groupSize), props,
                              [=](sycl::nd_item<N> it) SYCL_ESIMD_KERNEL { f(it); });
        });
      }
    #else
      static_assert(!hasTextures<F>, "texture images are not supported by large GRF kernels");
      lastEvent = syclQueue.parallel_for<F>(
        sycl::nd_range<N>(numGroups * groupSize, groupSize),
        getDepEvents(),
        [=](sycl::nd_item<N> it) SYCL_ESIMD_KERNEL
        {
          syclx::set_kernel_properties(syclx::kernel_properties::use_large_grf);
          f(it);
        });
    #endif
    }

    void submitHostFunc(std::function<void()>&& f, const Ref<CancellationToken>& ct) override;

    void wait() override;

    SYCLArch getArch() const { return device->getArch(); }
    int getMaxWorkGroupSize() const override { return maxWorkGroupSize; }

  private:
    template<typename Kernel>
    static constexpr bool hasTextures = KernelTextures<Kernel>::readCount + KernelTextures<Kernel>::writeCount > 0;

    // Enqueues a work-group ESIMD kernel with texture images, which are bound to image accessors
    template<int N, typename Kernel, typename... Properties>
    void submitESIMDTextureKernel(WorkDim<N> numGroups, WorkDim<N> groupSize, const Kernel& kernel,
                                  Properties... props)
    {
      const auto& bundle = getKernelBundle<Kernel>();
      lastEvent = syclQueue.submit([&](sycl::handler& cgh)
      {
        cgh.depends_on(getDepEvents());
        cgh.use_kernel_bundle(bundle);
        cgh.parallel_for<Kernel>(sycl::nd_range<N>(numGroups * groupSize, groupSize), props...,
                                 SYCLTextureKernelEntry<N, Kernel>(kernel, cgh));
      });
    }

    // Returns the executable kernel bundle of a kernel, which its submissions use. On first use, the
    // bundle is created and its Level Zero kernel gets the EU thread scheduling hint (see
    // schedulingHint), which applies to every submission through the bundle.
    template<typename Kernel>
    const sycl::kernel_bundle<sycl::bundle_state::executable>& getKernelBundle()
    {
      auto it = kernelBundles.find(typeid(Kernel));
      if (it != kernelBundles.end())
        return it->second;

      const sycl::kernel_id kernelID = sycl::get_kernel_id<Kernel>();
      auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
        syclQueue.get_context(), {syclQueue.get_device()}, {kernelID});
      if (schedulingHint)
        setSchedulingHint(bundle.get_kernel(kernelID));
      return kernelBundles.emplace(typeid(Kernel), std::move(bundle)).first->second;
    }

    void setSchedulingHint(const sycl::kernel& kernel);

    void submitBarrier();

    oidn_inline std::vector<sycl::event> getDepEvents()
    {
      if (!depEvents.empty())
        return std::move(depEvents); // override the default once
      else if (lastEvent)
        return {lastEvent.value()};  // default
      else
        return {};
    }

    SYCLDevice* device;
    ze_device_handle_t zeDevice = nullptr; // Level Zero device
    sycl::queue syclQueue;                 // all commands are submitted to this queue
    std::optional<sycl::event> lastEvent;  // the last submitted command, implicit dependency of the next command
    std::vector<sycl::event> depEvents;    // explicit dependencies of the next command, if not empty

    // Level Zero EU thread scheduling hint of the ESIMD kernels (0 = driver default)
    ze_scheduling_hint_exp_flags_t schedulingHint = 0;
    std::unordered_map<std::type_index, sycl::kernel_bundle<sycl::bundle_state::executable>> kernelBundles;

    int maxWorkGroupSize = 0;
  };

OIDN_NAMESPACE_END
