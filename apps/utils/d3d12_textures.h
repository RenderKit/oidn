// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "texture_context.h"
#include <d3d12.h>
#include <wrl/client.h>

OIDN_NAMESPACE_BEGIN

  // D3D12 device of an app passing its filter images in textures, which are shared with a D3D12 device or,
  // through Win32 handles, with a SYCL device on the same adapter
  class D3D12TextureContext final : public TextureContext
  {
  public:
    struct D3D12Texture final : Texture
    {
      Microsoft::WRL::ComPtr<ID3D12Resource> resource;
      bool output;
    };

    // Uses the first adapter supported by the Open Image Denoise device type (D3D12 or SYCL)
    explicit D3D12TextureContext(DeviceType deviceType);
    ~D3D12TextureContext();

    ID3D12Device* getDevice() const { return device.Get(); }

    // Format of a texture shared through a Win32 handle
    static TextureFormat getSharedTextureFormat(DXGI_FORMAT format);

    DeviceRef newDevice() override;
    std::shared_ptr<Texture> newTexture(const ImageBuffer& image, bool output) override;
    TextureRef shareTexture(const DeviceRef& oidnDevice, const Texture& texture, int numChannels) override;
    void write(Texture& texture, const ImageBuffer& image) override;
    void read(Texture& texture, ImageBuffer& image) override;

  private:
    D3D12TextureContext(const D3D12TextureContext&) = delete;
    D3D12TextureContext& operator =(const D3D12TextureContext&) = delete;

    Microsoft::WRL::ComPtr<ID3D12Resource> newStagingBuffer(size_t byteSize, D3D12_HEAP_TYPE heapType);
    void transition(ID3D12Resource* texture, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after);
    void executeAndWait();

    DeviceType deviceType;
    int physicalDeviceID = -1; // SYCL physical device of the adapter
    Microsoft::WRL::ComPtr<ID3D12Device> device;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> commandList;
    Microsoft::WRL::ComPtr<ID3D12Fence> fence;
    uint64_t fenceValue = 0;
    HANDLE fenceEvent = nullptr;
  };

OIDN_NAMESPACE_END
