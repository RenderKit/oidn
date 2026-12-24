// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "rtviewport_filter.h"

// Default weights
#if defined(OIDN_FILTER_RT)
  #include "weights/rtvsd_col_alb_nrm_i8.h" // spatial-only variant
  #include "weights/rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.h" // temporal + upscaling variant
#endif

OIDN_NAMESPACE_BEGIN

  RTViewportFilter::RTViewportFilter(const Ref<Device>& device, bool temporal)
    : KPUNetFilter(device)
  {
    this->temporal = temporal;
    // HDR and LDR color inputs are treated equally: the flag is always set, and drives the transfer
    // function, the autoexposure, and the model choice
    this->hdr = true;

    // The KxK kernel-prediction filter each model was trained with, which applies to user weights too
    models.col_alb_nrm.filterK              = 5;
    models.col_dsalb_nrm_rgh_z_mvzb.filterK = 3;

  #if defined(OIDN_FILTER_RT)
    models.col_alb_nrm.base              = blobs::weights::rtvsd_col_alb_nrm_i8;
    models.col_dsalb_nrm_rgh_z_mvzb.base = blobs::weights::rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8;
  #endif
  }

  std::shared_ptr<TransferFunction> RTViewportFilter::newTransferFunc()
  {
    if (!color && normal)
      return std::make_shared<TransferFunction>(TransferFunction::Type::Linear);
    else if (hdr)
      return std::make_shared<TransferFunction>(TransferFunction::Type::PU);
    else
      return std::make_shared<TransferFunction>(TransferFunction::Type::SRGB);
  }

  void RTViewportFilter::setImage(const std::string& name, const Ref<Image>& image)
  {
    // Each variant accepts only the images of its own models
    if (name == "color")
      setParam(color, image);
    else if (name == (temporal ? "diffuseAlbedo" : "albedo"))
      setParam(albedo, image);
    else if (name == "specularAlbedo" && temporal)
      setParam(specularAlbedo, image);
    else if (name == "normal")
      setParam(normal, image);
    else if (name == "roughness" && temporal)
      setParam(roughness, image);
    else if (name == "depth" && temporal)
      setParam(depth, image);
    else if ((name == "motion" || name == "motionBack") && temporal) // motion aliases motionBack
      setParam(motionBack, image);
    else if (name == "output")
      setParam(output, image);
    else
      KPUNetFilter::setImage(name, image);

    dirty = true;
  }

  void RTViewportFilter::setInt(const std::string& name, int value)
  {
    if (name == "cleanAux" && !temporal)
      setParam(cleanAux, value);
    else
      KPUNetFilter::setInt(name, value);

    dirty = true;
  }

  int RTViewportFilter::getInt(const std::string& name)
  {
    if (name == "cleanAux" && !temporal)
      return cleanAux;
    else
      return KPUNetFilter::getInt(name);
  }

  void RTViewportFilter::unset(const std::string& name)
  {
    if (name == "color")
      unsetParam(color);
    else if (name == (temporal ? "diffuseAlbedo" : "albedo"))
      unsetParam(albedo);
    else if (name == "specularAlbedo" && temporal)
      unsetParam(specularAlbedo);
    else if (name == "normal")
      unsetParam(normal);
    else if (name == "roughness" && temporal)
      unsetParam(roughness);
    else if (name == "depth" && temporal)
      unsetParam(depth);
    else if ((name == "motion" || name == "motionBack") && temporal)
      unsetParam(motionBack);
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
