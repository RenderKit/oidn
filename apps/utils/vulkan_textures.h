// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "texture_context.h"
#include <vulkan/vulkan.h>

OIDN_NAMESPACE_BEGIN

  // Vulkan device of an app passing its filter images in textures. Its queue is also the internal
  // queue of the device, which the app does not access while functions of the device are called.
  class VulkanTextureContext final : public TextureContext
  {
  public:
    struct VulkanTexture final : Texture
    {
      VkDevice device;
      VkImage image = VK_NULL_HANDLE;
      VkDeviceMemory memory = VK_NULL_HANDLE;
      VkImageView view = VK_NULL_HANDLE;
      VkFormat format;
      uint32_t width, height;
      bool output;

      explicit VulkanTexture(VkDevice device) : device(device) {}
      ~VulkanTexture();
    };

    VulkanTextureContext(); // uses the first physical device supported by Open Image Denoise
    ~VulkanTextureContext();

    VkDevice getDevice() const { return device; }

    DeviceRef newDevice() override;
    std::shared_ptr<Texture> newTexture(const ImageBuffer& image, bool output) override;
    TextureRef shareTexture(const DeviceRef& oidnDevice, const Texture& texture, int numChannels) override;
    void write(Texture& texture, const ImageBuffer& image) override;
    void read(Texture& texture, ImageBuffer& image) override;

  private:
    VulkanTextureContext(const VulkanTextureContext&) = delete;
    VulkanTextureContext& operator =(const VulkanTextureContext&) = delete;

    void destroy();
    VkDeviceMemory allocate(const VkMemoryRequirements& requirements, VkMemoryPropertyFlags flags);
    void copy(const VulkanTexture& texture, const ImageBuffer* srcImage, ImageBuffer* dstImage);
    void begin();
    void transition(VkImage image, VkImageLayout before, VkImageLayout after);
    void executeAndWait();

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t queueFamilyIndex = UINT32_MAX;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
  };

OIDN_NAMESPACE_END
