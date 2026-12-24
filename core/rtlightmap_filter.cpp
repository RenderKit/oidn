// Copyright 2019 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "rtlightmap_filter.h"

#if defined(OIDN_FILTER_RTLIGHTMAP)
  #include "weights/rtlightmap_hdr.h"
  #include "weights/rtlightmap_dir.h"
#endif

OIDN_NAMESPACE_BEGIN

  RTLightmapFilter::RTLightmapFilter(const Ref<Device>& device)
    : KPUNetFilter(device)
  {
    hdr = true;

    // The KxK kernel-prediction filter each model was trained with, which applies to user weights too
    models.col.filterK = 3;
    models.dir.filterK = 3;

  #if defined(OIDN_FILTER_RTLIGHTMAP)
    models.col.base = blobs::weights::rtlightmap_hdr;
    models.dir.base = blobs::weights::rtlightmap_dir;
  #endif
  }

  std::shared_ptr<TransferFunction> RTLightmapFilter::newTransferFunc()
  {
    if (hdr)
      return std::make_shared<TransferFunction>(TransferFunction::Type::Log);
    else
      return std::make_shared<TransferFunction>(TransferFunction::Type::Linear);
  }

  void RTLightmapFilter::setImage(const std::string& name, const Ref<Image>& image)
  {
    if (name == "color")
      setParam(color, image);
    else if (name == "output")
      setParam(output, image);
    else
      KPUNetFilter::setImage(name, image);

    dirty = true;
  }

  void RTLightmapFilter::setInt(const std::string& name, int value)
  {
    if (name == "directional")
    {
      setParam(directional, value);
      hdr = !directional;
    }
    else
      KPUNetFilter::setInt(name, value);

    dirty = true;
  }

  int RTLightmapFilter::getInt(const std::string& name)
  {
    if (name == "directional")
      return directional;
    else
      return KPUNetFilter::getInt(name);
  }

  void RTLightmapFilter::unset(const std::string& name)
  {
    if (name == "color")
      unsetParam(color);
    else if (name == "output")
      unsetParam(output);
    else
    {
      // opaque data (weights), scalar params and the exposure are handled by the base filter
      KPUNetFilter::unset(name);
      return;
    }

    dirty = true;
  }

OIDN_NAMESPACE_END
