// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "image_io.h"
#include <fstream>

#if defined(OIDN_USE_OPENIMAGEIO)
  #include <OpenImageIO/imageio.h>
#else
  #include "common/image_io_exr.h"
#endif

OIDN_NAMESPACE_BEGIN

  namespace
  {
    inline float srgbForward(float y)
    {
      return (y <= 0.0031308f) ? (12.92f * y) : (1.055f * std::pow(y, 1.f/2.4f) - 0.055f);
    }

    inline float srgbInverse(float x)
    {
      return (x <= 0.04045f) ? (x / 12.92f) : std::pow((x + 0.055f) / 1.055f, 2.4f);
    }

    void srgbForward(ImageBuffer& image)
    {
      for (size_t i = 0; i < image.getSize(); ++i)
        image.set(i, srgbForward(image.get(i)));
    }

    void srgbInverse(ImageBuffer& image)
    {
      for (size_t i = 0; i < image.getSize(); ++i)
        image.set(i, srgbInverse(image.get(i)));
    }

    std::string getExtension(const std::string& filename)
    {
      const size_t pos = filename.find_last_of('.');
      if (pos == std::string::npos)
        return ""; // no extension
      else
      {
        std::string ext = filename.substr(pos + 1);
        for (auto& c : ext) c = tolower(c);
        return ext;
      }
    }

    std::shared_ptr<ImageBuffer> loadImagePFM(const DeviceRef& device,
                                              const std::string& filename,
                                              DataType dataType,
                                              bool alignedFormat,
                                              Storage storage)
    {
      // Open the file
      std::ifstream file(filename, std::ios::binary);
      if (file.fail())
        throw std::runtime_error("cannot open image file: '" + filename + "'");

      // Read the header
      std::string id;
      file >> id;
      size_t C;
      if (id == "PF")
        C = 3;
      else if (id == "Pf")
        C = 1;
      else if (id == "P=")
        C = 2; // non-standard 2-channel format
      else
        throw std::runtime_error("invalid PFM image");

      if (dataType == DataType::Undefined)
        dataType = DataType::Float32;

      size_t H, W;
      file >> W >> H;

      float scale;
      file >> scale;

      file.get(); // skip newline

      if (file.fail())
        throw std::runtime_error("invalid PFM image");

      if (scale >= 0.f)
        throw std::runtime_error("big-endian PFM images are not supported");
      scale = fabs(scale);

      // Read the pixels
      const Format format = makeFormat(dataType, int(C), alignedFormat);
      auto image = std::make_shared<ImageBuffer>(device, W, H, format, storage);

      for (size_t h = 0; h < H; ++h)
      {
        for (size_t w = 0; w < W; ++w)
        {
          for (size_t c = 0; c < C; ++c)
          {
            float x;
            file.read(reinterpret_cast<char*>(&x), sizeof(float));
            if (file.fail())
              throw std::runtime_error("invalid PFM image: error reading pixel data");
            image->set(H-1-h, w, c, x * scale);
          }
        }
      }

      return image;
    }

    void saveImagePFM(const std::string& filename, const ImageBuffer& image)
    {
      const int H = image.getH();
      const int W = image.getW();
      const int C = image.getC();

      std::string id;
      if (C == 3)
        id = "PF";
      else if (C == 1)
        id = "Pf";
      else if (C == 2)
        id = "P="; // non-standard 2-channel format
      else
        throw std::runtime_error("unsupported number of channels for PFM image");

      // Open the file
      std::ofstream file(filename, std::ios::binary);
      if (file.fail())
        throw std::runtime_error("cannot open image file: '" + filename + "'");

      // Write the header
      file << id << std::endl;
      file << W << " " << H << std::endl;
      file << "-1.0" << std::endl;

      // Write the pixels
      for (int h = 0; h < H; ++h)
      {
        for (int w = 0; w < W; ++w)
        {
          for (int c = 0; c < C; ++c)
          {
            const float x = image.get<float>(H-1-h, w, c);
            file.write((char*)&x, sizeof(x));
          }
        }
      }
    }

    std::shared_ptr<ImageBuffer> loadImagePHM(const DeviceRef& device,
                                              const std::string& filename,
                                              DataType dataType,
                                              bool alignedFormat,
                                              Storage storage)
    {
      // Open the file
      std::ifstream file(filename, std::ios::binary);
      if (file.fail())
        throw std::runtime_error("cannot open image file: '" + filename + "'");

      // Read the header
      std::string id;
      file >> id;
      int C;
      if (id == "PH")
        C = 3;
      else if (id == "Ph")
        C = 1;
      else if (id == "P:")
        C = 2; // non-standard 2-channel format
      else
        throw std::runtime_error("invalid PHM image");

      if (dataType == DataType::Undefined)
        dataType = DataType::Float16;

      int H, W;
      file >> W >> H;

      float scale;
      file >> scale;

      file.get(); // skip newline

      if (file.fail())
        throw std::runtime_error("invalid PHM image");

      if (scale >= 0.f)
        throw std::runtime_error("big-endian PHM images are not supported");
      scale = fabs(scale);

      // Read the pixels
      const Format format = makeFormat(dataType, C, alignedFormat);
      auto image = std::make_shared<ImageBuffer>(device, W, H, format, storage);

      for (int h = 0; h < H; ++h)
      {
        for (int w = 0; w < W; ++w)
        {
          for (int c = 0; c < C; ++c)
          {
            half x;
            file.read((char*)&x, sizeof(x));
            if (scale == 1.f)
            {
              image->set(H-1-h, w, c, x);
            }
            else
            {
              const float xs = float(x) * scale;
              image->set(H-1-h, w, c, xs);
            }
          }
        }
      }

      if (file.fail())
        throw std::runtime_error("invalid PHM image");

      return image;
    }

    void saveImagePHM(const std::string& filename, const ImageBuffer& image)
    {
      const int H = image.getH();
      const int W = image.getW();
      const int C = image.getC();

      std::string id;
      if (C == 3)
        id = "PH";
      else if (C == 1)
        id = "Ph";
      else if (C == 2)
        id = "P:"; // non-standard 2-channel format
      else
        throw std::runtime_error("unsupported number of channels for PHM image");

      // Open the file
      std::ofstream file(filename, std::ios::binary);
      if (file.fail())
        throw std::runtime_error("cannot open image file: '" + filename + "'");

      // Write the header
      file << id << std::endl;
      file << W << " " << H << std::endl;
      file << "-1.0" << std::endl;

      // Write the pixels
      for (int h = 0; h < H; ++h)
      {
        for (int w = 0; w < W; ++w)
        {
          for (int c = 0; c < C; ++c)
          {
            const half x = image.get<half>(H-1-h, w, c);
            file.write((char*)&x, sizeof(x));
          }
        }
      }
    }

    void saveImagePPM(const std::string& filename, const ImageBuffer& image)
    {
      const int H = image.getH();
      const int W = image.getW();
      const int C = image.getC();

      std::string id;
      if (C == 3)
        id = "P6";
      else if (C == 1)
        id = "P5";
      else
        throw std::runtime_error("unsupported number of channels for PPM image");

      // Open the file
      std::ofstream file(filename, std::ios::binary);
      if (file.fail())
        throw std::runtime_error("cannot open image file: '" + filename + "'");

      // Write the header
      file << id << std::endl;
      file << W << " " << H << std::endl;
      file << "255" << std::endl;

      // Write the pixels
      for (int h = 0; h < H; ++h)
      {
        for (int w = 0; w < W; ++w)
        {
          for (int c = 0; c < C; ++c)
          {
            const float x = image.get<float>(h, w, c);
            const int ch = std::min(std::max(int(x * 255.f), 0), 255);
            file.put(char(ch));
          }
        }
      }
    }

  #ifdef OIDN_USE_OPENIMAGEIO
    std::shared_ptr<ImageBuffer> loadImageOIIO(const DeviceRef& device,
                                               const std::string& filename,
                                               DataType dataType,
                                               bool alignedFormat,
                                               Storage storage)
    {
      auto in = OIIO::ImageInput::open(filename);
      if (!in)
        throw std::runtime_error("cannot open image file: '" + filename + "'");

      const OIIO::ImageSpec& spec = in->spec();
      const int numChannels = std::min(spec.nchannels, 4);

      if (dataType == DataType::Undefined)
        dataType = (spec.channelformat(0) == OIIO::TypeDesc::HALF) ? DataType::Float16 : DataType::Float32;

      const Format format = makeFormat(dataType, numChannels, alignedFormat);
      auto image = std::make_shared<ImageBuffer>(device, spec.width, spec.height, format, storage);
      bool success = in->read_image(0, 0, 0, numChannels,
        dataType == DataType::Float16 ? OIIO::TypeDesc::HALF : OIIO::TypeDesc::FLOAT, image->getHostData(),
        image->getWByteStride());

      in->close();

  #if OIIO_VERSION < 10903
      OIIO::ImageInput::destroy(in);
  #endif

      if (!success)
        throw std::runtime_error("failed to read image data");

      return image;
    }

    void saveImageOIIO(const std::string& filename, const ImageBuffer& image)
    {
      auto out = OIIO::ImageOutput::create(filename);
      if (!out)
        throw std::runtime_error("cannot save unsupported image file format: '" + filename + "'");

      OIIO::TypeDesc format;
      switch (image.getDataType())
      {
      case DataType::Float32:
        format = OIIO::TypeDesc::FLOAT;
        break;
      case DataType::Float16:
        format = OIIO::TypeDesc::HALF;
        break;
      default:
        throw std::runtime_error("unsupported image data type");
      }

      OIIO::ImageSpec spec(image.getW(),
                           image.getH(),
                           image.getC(),
                           format);

      if (!out->open(filename, spec))
        throw std::runtime_error("cannot create image file: '" + filename + "'");
      bool success = out->write_image(format, image.getHostData(), image.getWByteStride());
      out->close();

  #if OIIO_VERSION < 10903
      OIIO::ImageOutput::destroy(out);
  #endif

      if (!success)
        throw std::runtime_error("failed to write image data");
    }
  #else
    std::shared_ptr<ImageBuffer> loadImageTinyEXR(const DeviceRef& device,
                                                  const std::string& filename,
                                                  DataType dataType,
                                                  bool alignedFormat,
                                                  Storage storage)
    {
      int W, H, C;
      DataType fileDataType;
      const auto pixels = loadImageEXR(std::filesystem::u8path(filename), W, H, C, fileDataType);
      if (dataType == DataType::Undefined)
        dataType = fileDataType;
      auto image = std::make_shared<ImageBuffer>(device, W, H,
        makeFormat(dataType, C, alignedFormat), storage);
      for (int h = 0; h < H; ++h)
        for (int w = 0; w < W; ++w)
          for (int c = 0; c < C; ++c)
            image->set(h, w, c, pixels[(size_t(h) * W + w) * C + c]);
      return image;
    }
  #endif

  } // namespace

  std::shared_ptr<ImageBuffer> loadImage(const DeviceRef& device,
                                         const std::string& filename,
                                         DataType dataType,
                                         bool alignedFormat,
                                         Storage storage)
  {
    const std::string ext = getExtension(filename);
    std::shared_ptr<ImageBuffer> image;

    if (ext == "pfm")
      image = loadImagePFM(device, filename, dataType, alignedFormat, storage);
    else if (ext == "phm")
      image = loadImagePHM(device, filename, dataType, alignedFormat, storage);
#if !defined(OIDN_USE_OPENIMAGEIO)
    else if (ext == "exr")
      image = loadImageTinyEXR(device, filename, dataType, alignedFormat, storage);
#endif
    else
#if OIDN_USE_OPENIMAGEIO
      image = loadImageOIIO(device, filename, dataType, alignedFormat, storage);
#else
      throw std::runtime_error("cannot load unsupported image file format: '" + filename + "'");
#endif

    return image;
  }

  void saveImage(const std::string& filename, const ImageBuffer& image)
  {
    const std::string ext = getExtension(filename);
    if (ext == "pfm")
      saveImagePFM(filename, image);
    else if (ext == "phm")
      saveImagePHM(filename, image);
    else if (ext == "ppm")
      saveImagePPM(filename, image);
#if !defined(OIDN_USE_OPENIMAGEIO)
    else if (ext == "exr")
      saveImageEXR(std::filesystem::u8path(filename), image.getHostData(),
                   int(image.getW()), int(image.getH()), int(image.getC()), image.getDataType(),
                   image.getWByteStride(), image.getW() * image.getWByteStride());
#endif
    else
#if OIDN_USE_OPENIMAGEIO
      saveImageOIIO(filename, image);
#else
      throw std::runtime_error("cannot write unsupported image file format: '" + filename + "'");
#endif
  }

  bool isSrgbImage(const std::string& filename)
  {
    const std::string ext = getExtension(filename);
    return ext != "pfm" && ext != "phm" && ext != "exr" && ext != "hdr";
  }

  std::shared_ptr<ImageBuffer> loadImage(const DeviceRef& device,
                                         const std::string& filename,
                                         bool srgb,
                                         DataType dataType,
                                         bool alignedFormat,
                                         Storage storage)
  {
    auto image = loadImage(device, filename, dataType, alignedFormat, storage);
    if (!srgb && isSrgbImage(filename))
      srgbInverse(*image);
    return image;
  }

  void saveImage(const std::string& filename, const ImageBuffer& image, bool srgb)
  {
    if (!srgb && isSrgbImage(filename))
    {
      std::shared_ptr<ImageBuffer> newImage = image.clone();
      srgbForward(*newImage);
      saveImage(filename, *newImage);
    }
    else
    {
      saveImage(filename, image);
    }
  }

OIDN_NAMESPACE_END
