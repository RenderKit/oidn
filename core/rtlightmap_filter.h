// Copyright 2019 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "kpunet_filter.h"

OIDN_NAMESPACE_BEGIN

  // RTLightmap: Ray traced lightmap denoiser
  class RTLightmapFilter final : public KPUNetFilter
  {
  public:
    explicit RTLightmapFilter(const Ref<Device>& device);

    void setImage(const std::string& name, const Ref<Image>& image) override;
    void setInt(const std::string& name, int value) override;
    int getInt(const std::string& name) override;
    void unset(const std::string& name) override;

  protected:
    std::shared_ptr<TransferFunction> newTransferFunc() override;
  };

OIDN_NAMESPACE_END
