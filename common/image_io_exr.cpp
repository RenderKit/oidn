// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "image_io_exr.h"
#include "tinyexr/tinyexr.h"
#include <fstream>
#include <numeric>

OIDN_NAMESPACE_BEGIN

  static void checkEXR(int result, const char* error)
  {
    std::unique_ptr<const char, decltype(&FreeEXRErrorMessage)> message(error, FreeEXRErrorMessage);
    if (result != TINYEXR_SUCCESS)
      throw std::runtime_error(error ? error : "failed to read or write EXR image");
  }

  std::vector<float> loadImageEXR(const std::filesystem::path& path,
                                  int& W, int& H, int& C, DataType& dataType)
  {
    const std::string filename = path.u8string();
    EXRVersion version;
    checkEXR(ParseEXRVersionFromFile(&version, filename.c_str()), nullptr);
    if (version.multipart || version.non_image)
      throw std::runtime_error("multipart and deep EXR images require OpenImageIO");

    EXRHeader header;
    InitEXRHeader(&header);
    std::unique_ptr<EXRHeader, decltype(&FreeEXRHeader)> headerOwner(&header, FreeEXRHeader);
    const char* error = nullptr;
    const int headerResult = ParseEXRHeaderFromFile(&header, &version, filename.c_str(), &error);
    checkEXR(headerResult, error);
    if (header.num_channels < 1)
      throw std::runtime_error("EXR image has no channels");
    const int64_t width = int64_t(header.data_window.max_x) - header.data_window.min_x + 1;
    const int64_t height = int64_t(header.data_window.max_y) - header.data_window.min_y + 1;
    if (width <= 0 || height <= 0 ||
        width > std::numeric_limits<int>::max() / height / header.num_channels)
      throw std::runtime_error("EXR image dimensions are invalid or too large");
    if (header.tiled && (header.tile_size_x <= 0 || header.tile_size_y <= 0))
      throw std::runtime_error("invalid EXR tile dimensions");

    for (int c = 0; c < header.num_channels; ++c)
    {
      if (header.channels[c].x_sampling != 1 || header.channels[c].y_sampling != 1)
        throw std::runtime_error("subsampled EXR channels require OpenImageIO");
      if (header.pixel_types[c] == TINYEXR_PIXELTYPE_HALF)
        header.requested_pixel_types[c] = TINYEXR_PIXELTYPE_FLOAT;
    }

    std::vector<int> channels(header.num_channels);
    std::iota(channels.begin(), channels.end(), 0);
    std::string layer;
    auto findChannel = [&](const char* name)
    {
      const std::string fullName = layer + name;
      return std::find_if(channels.begin(), channels.end(), [&](int c)
      {
        return fullName == header.channels[c].name;
      });
    };

    // Prefer unlayered RGB, otherwise select the first layer containing RGB channels.
    if (findChannel("R") == channels.end() && findChannel("G") == channels.end() &&
        findChannel("B") == channels.end())
      for (int c : channels)
      {
        const std::string name = header.channels[c].name;
        const size_t dot = name.rfind('.');
        if (dot != std::string::npos &&
            (name.substr(dot + 1) == "R" || name.substr(dot + 1) == "G" || name.substr(dot + 1) == "B"))
        {
          layer = name.substr(0, dot + 1);
          break;
        }
      }

    if (findChannel("R") != channels.end() || findChannel("G") != channels.end() ||
        findChannel("B") != channels.end())
    {
      auto dst = channels.begin();
      for (const char* name : {"R", "G", "B", "A"})
      {
        const auto src = findChannel(name);
        if (src != channels.end())
          std::iter_swap(dst++, src);
      }
    }
    else if (channels.size() == 2 && findChannel("Y") != channels.end() &&
             findChannel("A") != channels.end())
      std::iter_swap(channels.begin(), findChannel("Y"));

    C = std::min(header.num_channels, 4);
    dataType = DataType::Float16;
    for (int c = 0; c < C; ++c)
      if (header.pixel_types[channels[c]] != TINYEXR_PIXELTYPE_HALF)
        dataType = DataType::Float32;

    EXRImage image;
    InitEXRImage(&image);
    std::unique_ptr<EXRImage, decltype(&FreeEXRImage)> imageOwner(&image, FreeEXRImage);
    error = nullptr;
    const int imageResult = LoadEXRImageFromFile(&image, &header, filename.c_str(), &error);
    checkEXR(imageResult, error);
    W = image.width;
    H = image.height;
    std::vector<float> pixels(size_t(W) * H * C);
    auto copy = [&](unsigned char** planes, int width, int height, int stride, int wOffset, int hOffset)
    {
      for (int h = 0; h < height; ++h)
        for (int w = 0; w < width; ++w)
          for (int c = 0; c < C; ++c)
          {
            const int channel = channels[c];
            const size_t src = size_t(h) * stride + w;
            pixels[((size_t(h) + hOffset) * W + w + wOffset) * C + c] =
              header.pixel_types[channel] == TINYEXR_PIXELTYPE_UINT
                ? float(reinterpret_cast<const uint32_t*>(planes[channel])[src])
                : reinterpret_cast<const float*>(planes[channel])[src];
          }
    };

    if (header.tiled)
    {
      for (int i = 0; i < image.num_tiles; ++i)
      {
        const auto& tile = image.tiles[i];
        const int64_t w = int64_t(tile.offset_x) * header.tile_size_x;
        const int64_t h = int64_t(tile.offset_y) * header.tile_size_y;
        if (w < 0 || h < 0 || w >= W || h >= H)
          throw std::runtime_error("invalid EXR tile offset");
        copy(tile.images, std::min(tile.width, W - int(w)), std::min(tile.height, H - int(h)),
             header.tile_size_x, int(w), int(h));
      }
    }
    else
      copy(image.images, W, H, W, 0, 0);

    return pixels;
  }

  void saveImageEXR(const std::filesystem::path& path, const void* data,
                    int W, int H, int C, DataType dataType,
                    size_t wByteStride, size_t hByteStride)
  {
    if (W <= 0 || H <= 0 || C < 1 || C > 4 ||
        (dataType != DataType::Float16 && dataType != DataType::Float32))
      throw std::runtime_error("unsupported EXR image dimensions or data type");
    const size_t valueSize = dataType == DataType::Float16 ? sizeof(half) : sizeof(float);
    if (!isMulSafe(size_t(W), size_t(H)) || !isMulSafe(size_t(W) * H, valueSize * C))
      throw std::runtime_error("EXR image is too large");
    const size_t planeSize = size_t(W) * H * valueSize;
    std::vector<unsigned char> pixels(planeSize * C);
    std::vector<unsigned char*> planes(C);
    std::vector<EXRChannelInfo> channels(C);
    std::vector<int> types(C, dataType == DataType::Float16 ? TINYEXR_PIXELTYPE_HALF : TINYEXR_PIXELTYPE_FLOAT);
    const char* names[] = {"R", "G", "B", "A"};

    for (int c = 0; c < C; ++c)
    {
      // EXR channels are stored alphabetically: Y, GR, BGR, or ABGR.
      const int srcC = C - 1 - c;
      std::strcpy(channels[c].name, C == 1 ? "Y" : names[srcC]);
      channels[c].pixel_type = types[c];
      channels[c].x_sampling = channels[c].y_sampling = 1;
      planes[c] = pixels.data() + c * planeSize;
      for (int h = 0; h < H; ++h)
        for (int w = 0; w < W; ++w)
          std::memcpy(planes[c] + (size_t(h) * W + w) * valueSize,
                      static_cast<const char*>(data) + h * hByteStride + w * wByteStride + srcC * valueSize,
                      valueSize);
    }

    EXRImage image;
    InitEXRImage(&image);
    image.width = W;
    image.height = H;
    image.num_channels = C;
    image.images = planes.data();
    EXRHeader header;
    InitEXRHeader(&header);
    header.num_channels = C;
    header.channels = channels.data();
    header.pixel_types = types.data();
    header.requested_pixel_types = types.data();
    header.compression_type = TINYEXR_COMPRESSIONTYPE_ZIP;

    unsigned char* memory = nullptr;
    const char* error = nullptr;
    const size_t size = SaveEXRImageToMemory(&image, &header, &memory, &error);
    std::unique_ptr<unsigned char, decltype(&std::free)> output(memory, std::free);
    checkEXR(size ? TINYEXR_SUCCESS : TINYEXR_ERROR_SERIALIZATION_FAILED, error);
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(memory), size);
    file.close();
  }

OIDN_NAMESPACE_END
