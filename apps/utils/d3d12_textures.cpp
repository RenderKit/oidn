// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "d3d12_textures.h"
#include <dxgi1_6.h>
#include <stdexcept>

using Microsoft::WRL::ComPtr;

OIDN_NAMESPACE_BEGIN

  namespace
  {
    void checkError(HRESULT result, const char* what)
    {
      if (FAILED(result))
        throw std::runtime_error(std::string(what) + " failed");
    }

    DXGI_FORMAT getTextureFormat(int textureC, DataType dataType)
    {
      const bool float16 = dataType == DataType::Float16;
      switch (textureC)
      {
      case 1:  return float16 ? DXGI_FORMAT_R16_FLOAT : DXGI_FORMAT_R32_FLOAT;
      case 2:  return float16 ? DXGI_FORMAT_R16G16_FLOAT : DXGI_FORMAT_R32G32_FLOAT;
      case 4:  return float16 ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R32G32B32A32_FLOAT;
      default: throw std::runtime_error("unsupported number of image channels for a texture");
      }
    }

    D3D12_RESOURCE_STATES getFilterState(bool output)
    {
      return output ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    }
  }

  TextureFormat D3D12TextureContext::getSharedTextureFormat(DXGI_FORMAT format)
  {
    switch (format)
    {
    case DXGI_FORMAT_R16_FLOAT:          return TextureFormat::R16Float;
    case DXGI_FORMAT_R32_FLOAT:          return TextureFormat::R32Float;
    case DXGI_FORMAT_R16G16_FLOAT:       return TextureFormat::RG16Float;
    case DXGI_FORMAT_R32G32_FLOAT:       return TextureFormat::RG32Float;
    case DXGI_FORMAT_R16G16B16A16_FLOAT: return TextureFormat::RGBA16Float;
    case DXGI_FORMAT_R32G32B32A32_FLOAT: return TextureFormat::RGBA32Float;
    default: throw std::runtime_error("unsupported texture format");
    }
  }

  D3D12TextureContext::D3D12TextureContext(DeviceType deviceType)
    : deviceType(deviceType)
  {
    ComPtr<IDXGIFactory4> factory;
    checkError(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
    if (deviceType == DeviceType::SYCL)
    {
      for (int i = 0; i < getNumPhysicalDevices() && !device; ++i)
      {
        PhysicalDeviceRef physicalDevice(i);
        if (physicalDevice.get<DeviceType>("type") != DeviceType::SYCL || !physicalDevice.get<bool>("luidSupported"))
          continue;
        const OIDN_NAMESPACE::LUID luid = physicalDevice.get<OIDN_NAMESPACE::LUID>("luid");
        ::LUID adapterLUID{};
        memcpy(&adapterLUID, luid.bytes, sizeof(adapterLUID));
        ComPtr<IDXGIAdapter1> adapter;
        if (SUCCEEDED(factory->EnumAdapterByLuid(adapterLUID, IID_PPV_ARGS(&adapter))) &&
            SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))))
          physicalDeviceID = i;
      }
      if (!device)
        throw std::runtime_error("no D3D12 device on the adapter of a SYCL device found");
    }
    else
    {
      ComPtr<IDXGIAdapter1> adapter;
      for (UINT i = 0; !device && factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i)
      {
        if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))) &&
            !isD3D12DeviceSupported(device.Get()))
          device.Reset();
      }
      if (!device)
        throw std::runtime_error("no D3D12 device supported by Open Image Denoise found");
    }

    D3D12_COMMAND_QUEUE_DESC queueDesc{};
    queueDesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    checkError(device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
    checkError(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)),
               "CreateCommandAllocator");
    checkError(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
                                         IID_PPV_ARGS(&commandList)),
               "CreateCommandList");
    checkError(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
    fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!fenceEvent)
      throw std::runtime_error("CreateEvent failed");
  }

  D3D12TextureContext::~D3D12TextureContext()
  {
    CloseHandle(fenceEvent);
  }

  DeviceRef D3D12TextureContext::newDevice()
  {
    if (deviceType == DeviceType::SYCL)
      return PhysicalDeviceRef(physicalDeviceID).newDevice();
    return newD3D12Device(device.Get());
  }

  std::shared_ptr<TextureContext::Texture> D3D12TextureContext::newTexture(const ImageBuffer& image, bool output)
  {
    D3D12_HEAP_PROPERTIES heapProps{};
    heapProps.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = image.getW();
    desc.Height = UINT(image.getH());
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = getTextureFormat(getTextureC(image), image.getDataType());
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    desc.Flags = output ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;

    auto texture = std::make_shared<D3D12Texture>();
    texture->output = output;
    const D3D12_HEAP_FLAGS heapFlags = (deviceType == DeviceType::SYCL) ? D3D12_HEAP_FLAG_SHARED : D3D12_HEAP_FLAG_NONE;
    checkError(device->CreateCommittedResource(&heapProps, heapFlags, &desc,
                                               getFilterState(output), nullptr, IID_PPV_ARGS(&texture->resource)),
               "CreateCommittedResource");
    return texture;
  }

  TextureRef D3D12TextureContext::shareTexture(const DeviceRef& oidnDevice, const Texture& texture, int numChannels)
  {
    ID3D12Resource* resource = static_cast<const D3D12Texture&>(texture).resource.Get();
    if (deviceType != DeviceType::SYCL)
      return oidnDevice.newD3D12Texture(resource, numChannels);

    HANDLE handle = nullptr;
    checkError(device->CreateSharedHandle(resource, nullptr, GENERIC_ALL, nullptr, &handle), "CreateSharedHandle");
    const D3D12_RESOURCE_DESC desc = resource->GetDesc();
    TextureRef sharedTexture = oidnDevice.newTexture(ExternalMemoryTypeFlag::D3D12Resource, handle, nullptr,
                                                     getSharedTextureFormat(desc.Format),
                                                     size_t(desc.Width), size_t(desc.Height), numChannels);
    CloseHandle(handle);
    return sharedTexture;
  }

  void D3D12TextureContext::write(Texture& textureBase, const ImageBuffer& image)
  {
    ID3D12Resource* texture = static_cast<D3D12Texture&>(textureBase).resource.Get();
    const bool output = static_cast<D3D12Texture&>(textureBase).output;
    const D3D12_RESOURCE_DESC desc = texture->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    UINT64 byteSize = 0;
    device->GetCopyableFootprints(&desc, 0, 1, 0, &footprint, nullptr, nullptr, &byteSize);
    ComPtr<ID3D12Resource> staging = newStagingBuffer(size_t(byteSize), D3D12_HEAP_TYPE_UPLOAD);

    char* data = nullptr;
    checkError(staging->Map(0, nullptr, reinterpret_cast<void**>(&data)), "Map");
    packTexels(image, data + footprint.Offset, footprint.Footprint.RowPitch);
    staging->Unmap(0, nullptr);

    D3D12_TEXTURE_COPY_LOCATION dst{};
    dst.pResource = texture;
    dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    D3D12_TEXTURE_COPY_LOCATION src{};
    src.pResource = staging.Get();
    src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    src.PlacedFootprint = footprint;

    transition(texture, getFilterState(output), D3D12_RESOURCE_STATE_COPY_DEST);
    commandList->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, getFilterState(output));
    executeAndWait();
  }

  void D3D12TextureContext::read(Texture& textureBase, ImageBuffer& image)
  {
    ID3D12Resource* texture = static_cast<D3D12Texture&>(textureBase).resource.Get();
    const bool output = static_cast<D3D12Texture&>(textureBase).output;
    const D3D12_RESOURCE_DESC desc = texture->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    UINT64 byteSize = 0;
    device->GetCopyableFootprints(&desc, 0, 1, 0, &footprint, nullptr, nullptr, &byteSize);
    ComPtr<ID3D12Resource> staging = newStagingBuffer(size_t(byteSize), D3D12_HEAP_TYPE_READBACK);

    D3D12_TEXTURE_COPY_LOCATION dst{};
    dst.pResource = staging.Get();
    dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint = footprint;
    D3D12_TEXTURE_COPY_LOCATION src{};
    src.pResource = texture;
    src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;

    transition(texture, getFilterState(output), D3D12_RESOURCE_STATE_COPY_SOURCE);
    commandList->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, getFilterState(output));
    executeAndWait();

    void* mapped = nullptr;
    checkError(staging->Map(0, nullptr, &mapped), "Map");
    unpackTexels(static_cast<const char*>(mapped) + footprint.Offset, footprint.Footprint.RowPitch, image);
    staging->Unmap(0, nullptr);
  }

  ComPtr<ID3D12Resource> D3D12TextureContext::newStagingBuffer(size_t byteSize, D3D12_HEAP_TYPE heapType)
  {
    D3D12_HEAP_PROPERTIES heapProps{};
    heapProps.Type = heapType;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = byteSize;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    const D3D12_RESOURCE_STATES state = (heapType == D3D12_HEAP_TYPE_UPLOAD) ? D3D12_RESOURCE_STATE_GENERIC_READ
                                                                              : D3D12_RESOURCE_STATE_COPY_DEST;
    ComPtr<ID3D12Resource> buffer;
    checkError(device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                               IID_PPV_ARGS(&buffer)),
               "CreateCommittedResource");
    return buffer;
  }

  void D3D12TextureContext::transition(ID3D12Resource* texture,
                                       D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
  {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = texture;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = before;
    barrier.Transition.StateAfter = after;
    commandList->ResourceBarrier(1, &barrier);
  }

  void D3D12TextureContext::executeAndWait()
  {
    checkError(commandList->Close(), "Close");
    ID3D12CommandList* commandLists[] = {commandList.Get()};
    queue->ExecuteCommandLists(1, commandLists);
    checkError(queue->Signal(fence.Get(), ++fenceValue), "Signal");
    checkError(fence->SetEventOnCompletion(fenceValue, fenceEvent), "SetEventOnCompletion");
    WaitForSingleObject(fenceEvent, INFINITE);
    checkError(allocator->Reset(), "Reset");
    checkError(commandList->Reset(allocator.Get(), nullptr), "Reset");
  }

OIDN_NAMESPACE_END
