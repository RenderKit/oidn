// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "device.h"

OIDN_NAMESPACE_BEGIN

  // Texture of a graphics API, accessed by kernels with typed loads and stores that convert its
  // channels from and to floats
  class Texture : public RefCount
  {
  public:
    explicit Texture(const Ref<Device>& device) : device(device) {}

    Device* getDevice() const { return device.get(); }

    int getC() const { return C; } // number of channels used by filters
    int getH() const { return H; }
    int getW() const { return W; }

    bool isReadable() const { return readable; }
    bool isWritable() const { return writable; }

    // Determines whether the textures are views of the same graphics API resource
    virtual bool isSameResource(const Texture& other) const = 0;

  protected:
    int C = 0, H = 0, W = 0;
    bool readable = false, writable = false;

  private:
    Ref<Device> device; // user objects must keep a reference to the device
  };

OIDN_NAMESPACE_END
