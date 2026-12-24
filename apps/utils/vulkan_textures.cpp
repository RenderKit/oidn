// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "vulkan_textures.h"
#include <cstring>
#include <stdexcept>
#include <vector>

OIDN_NAMESPACE_BEGIN

  namespace
  {
    void checkError(VkResult result, const char* what)
    {
      if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(what) + " failed");
    }

    VkFormat getTextureFormat(int textureC, DataType dataType)
    {
      const bool float16 = dataType == DataType::Float16;
      switch (textureC)
      {
      case 1:  return float16 ? VK_FORMAT_R16_SFLOAT : VK_FORMAT_R32_SFLOAT;
      case 2:  return float16 ? VK_FORMAT_R16G16_SFLOAT : VK_FORMAT_R32G32_SFLOAT;
      case 4:  return float16 ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R32G32B32A32_SFLOAT;
      default: throw std::runtime_error("unsupported number of image channels for a texture");
      }
    }

    VkImageLayout getFilterLayout(bool output)
    {
      return output ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
  }

  VulkanTextureContext::VulkanTexture::~VulkanTexture()
  {
    vkDestroyImageView(device, view, nullptr);
    vkDestroyImage(device, image, nullptr);
    vkFreeMemory(device, memory, nullptr);
  }

  VulkanTextureContext::VulkanTextureContext()
  {
    try
    {
      VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
      appInfo.apiVersion = VK_API_VERSION_1_2;
      VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
      instanceInfo.pApplicationInfo = &appInfo;
      checkError(vkCreateInstance(&instanceInfo, nullptr, &instance), "vkCreateInstance");

      uint32_t numPhysicalDevices = 0;
      checkError(vkEnumeratePhysicalDevices(instance, &numPhysicalDevices, nullptr), "vkEnumeratePhysicalDevices");
      std::vector<VkPhysicalDevice> physicalDevices(numPhysicalDevices);
      checkError(vkEnumeratePhysicalDevices(instance, &numPhysicalDevices, physicalDevices.data()),
                 "vkEnumeratePhysicalDevices");
      for (VkPhysicalDevice curPhysicalDevice : physicalDevices)
      {
        if (!physicalDevice && isVulkanDeviceSupported(instance, curPhysicalDevice))
          physicalDevice = curPhysicalDevice;
      }
      if (!physicalDevice)
        throw std::runtime_error("no Vulkan device supported by Open Image Denoise found");

      // A graphics and compute queue, like the main queue of a renderer
      uint32_t numQueueFamilies = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &numQueueFamilies, nullptr);
      std::vector<VkQueueFamilyProperties> queueFamilies(numQueueFamilies);
      vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &numQueueFamilies, queueFamilies.data());
      const VkQueueFlags queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
      for (uint32_t i = 0; i < numQueueFamilies && queueFamilyIndex == UINT32_MAX; ++i)
      {
        if ((queueFamilies[i].queueFlags & queueFlags) == queueFlags)
          queueFamilyIndex = i;
      }
      if (queueFamilyIndex == UINT32_MAX)
        throw std::runtime_error("no Vulkan graphics and compute queue found");

      const float queuePriority = 1.f;
      VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
      queueInfo.queueFamilyIndex = queueFamilyIndex;
      queueInfo.queueCount = 1;
      queueInfo.pQueuePriorities = &queuePriority;
      VkPhysicalDeviceVulkan12Features features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
      features12.bufferDeviceAddress = VK_TRUE;
      VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &features12};
      deviceInfo.queueCreateInfoCount = 1;
      deviceInfo.pQueueCreateInfos = &queueInfo;
      checkError(vkCreateDevice(physicalDevice, &deviceInfo, nullptr, &device), "vkCreateDevice");
      vkGetDeviceQueue(device, queueFamilyIndex, 0, &queue);

      VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
      poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
      poolInfo.queueFamilyIndex = queueFamilyIndex;
      checkError(vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool), "vkCreateCommandPool");
      VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
      allocInfo.commandPool = commandPool;
      allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      allocInfo.commandBufferCount = 1;
      checkError(vkAllocateCommandBuffers(device, &allocInfo, &commandBuffer), "vkAllocateCommandBuffers");
      VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
      checkError(vkCreateFence(device, &fenceInfo, nullptr, &fence), "vkCreateFence");
    }
    catch (...)
    {
      destroy();
      throw;
    }
  }

  VulkanTextureContext::~VulkanTextureContext()
  {
    destroy();
  }

  void VulkanTextureContext::destroy()
  {
    if (device)
    {
      vkDestroyFence(device, fence, nullptr);
      vkDestroyCommandPool(device, commandPool, nullptr);
      vkDestroyDevice(device, nullptr);
    }
    if (instance)
      vkDestroyInstance(instance, nullptr);
  }

  DeviceRef VulkanTextureContext::newDevice()
  {
    return newVulkanDevice(instance, physicalDevice, device, queue, queueFamilyIndex);
  }

  std::shared_ptr<TextureContext::Texture> VulkanTextureContext::newTexture(const ImageBuffer& image, bool output)
  {
    auto texture = std::make_shared<VulkanTexture>(device);
    texture->format = getTextureFormat(getTextureC(image), image.getDataType());
    texture->width  = uint32_t(image.getW());
    texture->height = uint32_t(image.getH());
    texture->output = output;

    VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = texture->format;
    imageInfo.extent = {texture->width, texture->height, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = (output ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT) |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    checkError(vkCreateImage(device, &imageInfo, nullptr, &texture->image), "vkCreateImage");

    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(device, texture->image, &requirements);
    texture->memory = allocate(requirements, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    checkError(vkBindImageMemory(device, texture->image, texture->memory, 0), "vkBindImageMemory");

    VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = texture->image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = texture->format;
    viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    checkError(vkCreateImageView(device, &viewInfo, nullptr, &texture->view), "vkCreateImageView");

    begin();
    transition(texture->image, VK_IMAGE_LAYOUT_UNDEFINED, getFilterLayout(output));
    executeAndWait();
    return texture;
  }

  TextureRef VulkanTextureContext::shareTexture(const DeviceRef& oidnDevice, const Texture& textureBase,
                                                int numChannels)
  {
    const VulkanTexture& texture = static_cast<const VulkanTexture&>(textureBase);
    return oidnDevice.newVulkanTexture(texture.view, texture.image, texture.format,
                                       texture.width, texture.height, numChannels);
  }

  void VulkanTextureContext::write(Texture& texture, const ImageBuffer& image)
  {
    copy(static_cast<VulkanTexture&>(texture), &image, nullptr);
  }

  void VulkanTextureContext::read(Texture& texture, ImageBuffer& image)
  {
    copy(static_cast<VulkanTexture&>(texture), nullptr, &image);
  }

  void VulkanTextureContext::copy(const VulkanTexture& texture, const ImageBuffer* srcImage, ImageBuffer* dstImage)
  {
    const bool toTexture = srcImage != nullptr;
    const ImageBuffer& image = toTexture ? *srcImage : *dstImage;
    const size_t texelByteSize = size_t(getTextureC(image)) * (image.getDataType() == DataType::Float16 ? 2 : 4);
    const size_t rowPitch = texture.width * texelByteSize;
    const size_t byteSize = rowPitch * texture.height;

    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = byteSize;
    bufferInfo.usage = toTexture ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer staging = VK_NULL_HANDLE;
    checkError(vkCreateBuffer(device, &bufferInfo, nullptr, &staging), "vkCreateBuffer");
    VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
    char* texels = nullptr;

    try
    {
      VkMemoryRequirements requirements{};
      vkGetBufferMemoryRequirements(device, staging, &requirements);
      stagingMemory = allocate(requirements, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
      checkError(vkBindBufferMemory(device, staging, stagingMemory, 0), "vkBindBufferMemory");
      checkError(vkMapMemory(device, stagingMemory, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&texels)),
                 "vkMapMemory");
      if (toTexture)
        packTexels(*srcImage, texels, rowPitch);

      const VkImageLayout copyLayout = toTexture ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                                                 : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
      VkBufferImageCopy region{};
      region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      region.imageExtent = {texture.width, texture.height, 1};

      begin();
      transition(texture.image, getFilterLayout(texture.output), copyLayout);
      if (toTexture)
        vkCmdCopyBufferToImage(commandBuffer, staging, texture.image, copyLayout, 1, &region);
      else
        vkCmdCopyImageToBuffer(commandBuffer, texture.image, copyLayout, staging, 1, &region);
      transition(texture.image, copyLayout, getFilterLayout(texture.output));
      executeAndWait();

      if (!toTexture)
        unpackTexels(texels, rowPitch, *dstImage);
    }
    catch (...)
    {
      vkDestroyBuffer(device, staging, nullptr);
      vkFreeMemory(device, stagingMemory, nullptr);
      throw;
    }

    vkDestroyBuffer(device, staging, nullptr);
    vkFreeMemory(device, stagingMemory, nullptr);
  }

  VkDeviceMemory VulkanTextureContext::allocate(const VkMemoryRequirements& requirements, VkMemoryPropertyFlags flags)
  {
    VkPhysicalDeviceMemoryProperties memoryProps{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memoryProps);
    uint32_t memoryTypeIndex = UINT32_MAX;
    for (uint32_t i = 0; i < memoryProps.memoryTypeCount && memoryTypeIndex == UINT32_MAX; ++i)
    {
      if ((requirements.memoryTypeBits & (1u << i)) && (memoryProps.memoryTypes[i].propertyFlags & flags) == flags)
        memoryTypeIndex = i;
    }
    if (memoryTypeIndex == UINT32_MAX)
      throw std::runtime_error("no suitable Vulkan memory type");

    VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocInfo.allocationSize = requirements.size;
    allocInfo.memoryTypeIndex = memoryTypeIndex;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    checkError(vkAllocateMemory(device, &allocInfo, nullptr, &memory), "vkAllocateMemory");
    return memory;
  }

  void VulkanTextureContext::begin()
  {
    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    checkError(vkBeginCommandBuffer(commandBuffer, &beginInfo), "vkBeginCommandBuffer");
  }

  // Records a layout transition that waits for and makes visible all previous accesses
  void VulkanTextureContext::transition(VkImage image, VkImageLayout before, VkImageLayout after)
  {
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.oldLayout = before;
    barrier.newLayout = after;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                         0, nullptr, 0, nullptr, 1, &barrier);
  }

  void VulkanTextureContext::executeAndWait()
  {
    // Make the copied texels visible to the host
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                         1, &barrier, 0, nullptr, 0, nullptr);

    checkError(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer");
    VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;
    checkError(vkQueueSubmit(queue, 1, &submitInfo, fence), "vkQueueSubmit");
    checkError(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    checkError(vkResetFences(device, 1, &fence), "vkResetFences");
    checkError(vkResetCommandBuffer(commandBuffer, 0), "vkResetCommandBuffer");
  }

OIDN_NAMESPACE_END
