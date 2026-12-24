// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "disocclusion.h"

OIDN_NAMESPACE_BEGIN

  Disocclusion::Disocclusion(const DisocclusionDesc& desc)
    : DisocclusionDesc(desc)
  {
    if (dilatedMotionDisoccSlopeDesc.getRank() != 3 || dilatedMotionDisoccSlopeDesc.getC() != 4)
      throw std::invalid_argument("invalid disocclusion combined motion/disocc/slope descriptor");
    if (dilatedDepthDesc.getRank() != 3 || dilatedDepthDesc.getC() != 1)
      throw std::invalid_argument("invalid disocclusion dilated depth descriptor");
    if (dilatedDepthDesc.getH() != dilatedMotionDisoccSlopeDesc.getH() ||
        dilatedDepthDesc.getW() != dilatedMotionDisoccSlopeDesc.getW())
      throw std::invalid_argument("disocclusion output dimensions mismatch");
  }

  void Disocclusion::setSrc(const Ref<Image>& motionBack, const Ref<Image>& depth)
  {
    if (!motionBack || !depth)
      throw std::invalid_argument("invalid disocclusion source image");
    this->motionBack = motionBack;
    this->depth      = depth;
  }

  void Disocclusion::setDilatedMotionDisoccSlope(const Ref<Tensor>& dilatedMotionDisoccSlope)
  {
    if (!dilatedMotionDisoccSlope || dilatedMotionDisoccSlope->getDesc() != dilatedMotionDisoccSlopeDesc)
      throw std::invalid_argument("invalid disocclusion combined motion/disocc/slope tensor");
    this->dilatedMotionDisoccSlope = dilatedMotionDisoccSlope;
  }

  void Disocclusion::setDilatedDepth(const Ref<Tensor>& dilatedDepthRead,
                                     const Ref<Tensor>& dilatedDepthWrite)
  {
    if (!dilatedDepthRead || dilatedDepthRead->getDesc() != dilatedDepthDesc ||
        !dilatedDepthWrite || dilatedDepthWrite->getDesc() != dilatedDepthDesc)
      throw std::invalid_argument("invalid disocclusion dilated depth tensor");
    if (dilatedDepthRead == dilatedDepthWrite)
      throw std::invalid_argument("disocclusion dilated depth read/write must be distinct buffers");
    this->dilatedDepthRead  = dilatedDepthRead;
    this->dilatedDepthWrite = dilatedDepthWrite;
  }

  void Disocclusion::setParams(float jitterX, float jitterY,
                               float prevJitterX, float prevJitterY,
                               float nearZ, float farZ, bool invertedDepth,
                               float motionScaleX, float motionScaleY,
                               float disoccThreshold)
  {
    assert(jitterX >= -0.5f && jitterX <= 0.5f && jitterY >= -0.5f && jitterY <= 0.5f);
    assert(prevJitterX >= -0.5f && prevJitterX <= 0.5f && prevJitterY >= -0.5f && prevJitterY <= 0.5f);
    this->jitterX         = jitterX;
    this->jitterY         = jitterY;
    this->prevJitterX     = prevJitterX;
    this->prevJitterY     = prevJitterY;
    this->nearZ           = nearZ;
    this->farZ            = farZ;
    this->invertedDepth   = invertedDepth;
    this->motionScaleX    = motionScaleX;
    this->motionScaleY    = motionScaleY;
    this->disoccThreshold = disoccThreshold;
  }

  void Disocclusion::check()
  {
    if (!motionBack || !depth)
      throw std::logic_error("disocclusion source image not set");
    if (!dilatedMotionDisoccSlope)
      throw std::logic_error("disocclusion destination tensor not set");
    if (!dilatedDepthRead || !dilatedDepthWrite)
      throw std::logic_error("disocclusion dilated depth tensor not set");
  }

OIDN_NAMESPACE_END
