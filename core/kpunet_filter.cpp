// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "kpunet_filter.h"
#include "tza.h"
#include <cstdlib>
#include <cstring>
#include <cstdint>

OIDN_NAMESPACE_BEGIN

  KPUNetFilter::KPUNetFilter(const Ref<Device>& device)
    : Filter(device)
  {}

  void KPUNetFilter::setData(const std::string& name, const Data& data)
  {
    if (name == "weights")
      setParam(userWeightsBlob, data);
    else
      throw Exception(Error::InvalidArgument, "unknown filter parameter or type mismatch: '" + name + "'");

    dirty = true;
  }

  void KPUNetFilter::updateData(const std::string& name)
  {
    if (name == "weights")
      dirtyParam |= userWeightsBlob;
    else
      throw Exception(Error::InvalidArgument, "unknown filter parameter or type mismatch: '" + name + "'");

    dirty = true;
  }

  void KPUNetFilter::setInt(const std::string& name, int value)
  {
    /*
    if (name == "quality")
    {
      Quality qualityValue = static_cast<Quality>(value);
      if (qualityValue == Quality::Default)
        qualityValue = defaultQuality;
      else if (qualityValue != Quality::High && qualityValue != Quality::Balanced &&
               qualityValue != Quality::Fast)
        throw Exception(Error::InvalidArgument, "unknown filter quality mode");
      setParam(quality, qualityValue);
    }
    else if (name == "maxMemoryMB")
      setParam(maxMemoryMB, value);
    else
    */
    if (name == "hwDepth" && temporal)
      setParam(hwDepth, value);
    else if (name == "invertedDepth" && temporal)
      // Selects only the coefficients of the depth conversion, so it does not rebuild the filter
      invertedDepth = bool(value);
    else if (name == "resetHistory" && temporal)
      // A one-shot flag consumed by the next execute(); it does not change the graph, so assign it
      // directly instead of via setParam (which would mark the filter for a costly rebuild).
      resetHistory = value;
    else
      throw Exception(Error::InvalidArgument, "unknown filter parameter or type mismatch: '" + name + "'");

    dirty = true;
  }

  int KPUNetFilter::getInt(const std::string& name)
  {
    /*
    if (name == "quality")
      return static_cast<int>(quality);
    else if (name == "maxMemoryMB")
      return maxMemoryMB;
    else if (name == "tileAlignment")
      return tileAlignment;
    else if (name == "alignment")
    {
      device->printWarning("filter parameter 'alignment' is deprecated, use 'tileAlignment' instead");
      return tileAlignment;
    }
    else if (name == "tileOverlap")
      return tileOverlap;
    else if (name == "overlap")
    {
      device->printWarning("filter parameter 'overlap' is deprecated, use 'tileOverlap' instead");
      return tileOverlap;
    }
    else
    */
    if (name == "hwDepth" && temporal)
      return hwDepth;
    else if (name == "invertedDepth" && temporal)
      return invertedDepth.value_or(false);
    else if (name == "resetHistory" && temporal)
      return resetHistory;
    else
      throw Exception(Error::InvalidArgument, "unknown filter parameter or type mismatch: '" + name + "'");
  }

  void KPUNetFilter::setFloat(const std::string& name, float value)
  {
    if (name == "exposure")
    {
      exposure = value;
      exposureImage = nullptr;
    }
    else if (name == "cameraNear" && temporal)
    {
      if (value <= 0.f)
        device->printWarning("filter parameter 'cameraNear' set to a non-positive value, "
                             "which may degrade quality");
      nearZ = value;
    }
    else if (name == "cameraFar" && temporal)
    {
      if (value <= 0.f)
        device->printWarning("filter parameter 'cameraFar' set to a non-positive value, "
                             "which may degrade quality");
      farZ = value;
    }
    else
      throw Exception(Error::InvalidArgument, "unknown filter parameter or type mismatch: '" + name + "'");

    dirty = true;
  }

  float KPUNetFilter::getFloat(const std::string& name)
  {
    if (name == "exposure" && !exposureImage)
      return exposure.value_or(std::numeric_limits<float>::quiet_NaN());
    else if (name == "cameraNear" && temporal)
      return nearZ.value_or(std::numeric_limits<float>::quiet_NaN());
    else if (name == "cameraFar" && temporal)
      return farZ.value_or(std::numeric_limits<float>::quiet_NaN());
    else
      throw Exception(Error::InvalidArgument, "unknown filter parameter or type mismatch: '" + name + "'");
  }

  void KPUNetFilter::setFloat2(const std::string& name, float x, float y)
  {
    if (name == "jitterOffset" && temporal)
    {
      const float sx = math::clamp(math::nan_to_zero(x), -0.5f, 0.5f);
      const float sy = math::clamp(math::nan_to_zero(y), -0.5f, 0.5f);
      if (sx != x || sy != y)
        device->printWarning("filter parameter 'jitterOffset' is outside [-0.5, 0.5] and has been sanitized");
      jitterX = sx;
      jitterY = sy;
    }
    else if (name == "motionScale" && temporal)
    {
      motionScaleX = x;
      motionScaleY = y;
    }
    else
      throw Exception(Error::InvalidArgument, "unknown filter parameter or type mismatch: '" + name + "'");

    dirty = true;
  }

  void KPUNetFilter::getFloat2(const std::string& name, float& x, float& y)
  {
    if (name == "jitterOffset" && temporal)
    {
      x = jitterX;
      y = jitterY;
    }
    else if (name == "motionScale" && temporal)
    {
      x = motionScaleX;
      y = motionScaleY;
    }
    else
      throw Exception(Error::InvalidArgument, "unknown filter parameter or type mismatch: '" + name + "'");
  }

  void KPUNetFilter::setImage(const std::string& name, const Ref<Image>& image)
  {
    if (name == "exposure")
    {
      checkImageAccess(image);
      exposureImage = (image && *image) ? image : nullptr;
      exposure.reset();
    }
    else
      throw Exception(Error::InvalidArgument, "unknown filter parameter or type mismatch: '" + name + "'");

    dirty = true;
  }

  void KPUNetFilter::unset(const std::string& name)
  {
    if (name == "exposure")
    {
      exposure.reset();
      exposureImage = nullptr;
    }
    else if (name == "invertedDepth" && temporal)
      invertedDepth.reset();
    else if (name == "cameraNear" && temporal)
      nearZ.reset();
    else if (name == "cameraFar" && temporal)
      farZ.reset();
    else if (name == "weights")
      unsetParam(userWeightsBlob);
    else
      throw Exception(Error::InvalidArgument, "unknown filter parameter or type mismatch: '" + name + "'");

    dirty = true;
  }

  // Returns whether the filter has lost the scratch memory it was initialized with, which happens
  // if reallocating the scratch heap fails, e.g. when another filter runs out of memory.
  bool KPUNetFilter::isScratchLost() const
  {
    for (const auto& instance : instances)
    {
      if (instance.graph->isScratchLost())
        return true;
    }
    return false;
  }

  void KPUNetFilter::commit()
  {
  #if defined(OIDN_DEBUG_TEMPORAL_CAPTURE)
    if (!captureInitialized)
    {
      if (temporal)
        capture = DebugCapture::create(device.get());
      captureInitialized = true;
    }
  #endif

    // The filter must be re-initialized if its scratch memory has been lost, otherwise it would
    // be left referring to memory which no longer exists
    if (isScratchLost())
      dirtyParam = true;

    if (!dirty && !dirtyParam)
      return;

    checkImageStorage();

    // Checked at every commit because these parameters do not rebuild the filter
    if (hwDepth && !invertedDepth)
      throw Exception(Error::InvalidOperation,
                      "filter parameter 'invertedDepth' must be set if 'hwDepth' is enabled");
    if (hwDepth && !nearZ)
      throw Exception(Error::InvalidOperation,
                      "filter parameter 'cameraNear' must be set if 'hwDepth' is enabled");
    if (hwDepth && !farZ)
      throw Exception(Error::InvalidOperation,
                      "filter parameter 'cameraFar' must be set if 'hwDepth' is enabled");
    if (!hwDepth && invertedDepth.value_or(false))
      throw Exception(Error::InvalidOperation,
                      "filter parameter 'invertedDepth' cannot be enabled without 'hwDepth'");

    // Checked at every commit because the exposure does not rebuild the filter
    if (exposureImage &&
        (exposureImage->getW() != 1 || exposureImage->getH() != 1 || exposureImage->getC() != 1))
      throw Exception(Error::InvalidOperation, "the exposure image must have a size of 1x1 and 1 channel");

    // Determine whether in-place filtering is required
    bool inplaceNew = output &&
                      ((color  && output->overlaps(*color))  ||
                       (albedo && output->overlaps(*albedo)) ||
                       (normal && output->overlaps(*normal)));
    setParam(inplace, inplaceNew);

    if (dirtyParam)
    {
      // Make sure that all asynchronous operations have completed
      device->waitAndThrow();

      // (Re-)Initialize the filter
      device->execute([&]() { init(); });

      // Clean up the device memory if the memory usage limit has been reduced
      if (maxMemoryMB >= 0 && (maxMemoryMB < prevMaxMemoryMB || prevMaxMemoryMB < 0))
        device->trimScratch();
      prevMaxMemoryMB = maxMemoryMB;
    }

    dirty = false;
    dirtyParam = false;
  }

  void KPUNetFilter::resetHistoryState()
  {
    frameIndex = 0;
    prevJitterX = prevJitterY = 0.f;
    prevAutoexposure = false;

    if (temporal)
      device->printDebug("Temporal history reset");

  #if defined(OIDN_DEBUG_TEMPORAL_CAPTURE)
    if (capture)
      capture->reset();
  #endif
  }

  void KPUNetFilter::execute(SyncMode sync)
  {
    if (dirty)
      throw Exception(Error::InvalidOperation, "changes to the filter are not committed");
    if (isScratchLost())
      throw Exception(Error::InvalidOperation,
                      "the memory of the filter has been lost, it must be committed again");

    if (H <= 0 || W <= 0)
      return;

    // A one-shot history reset requested via the "resetHistory" parameter: restart the temporal
    // sequence at frame 0. This resets the frame index and previous-frame params here, which makes
    // the per-frame logic below re-zero the recurrence buffers (prev output/hidden, dilated depth)
    // and recompute the autoexposure without smoothing -- exactly as on the first execute of a
    // freshly created filter.
    if (resetHistory)
    {
      resetHistoryState();
      resetHistory = false;
    }

    device->execute([&]()
    {
    #if defined(OIDN_DEBUG_TEMPORAL_CAPTURE)
      if (capture)
      {
        DebugCapture::Params params;
        params.exposure = exposure;
        params.jitterOffset = {jitterX, jitterY};
        params.motionScale = {motionScaleX, motionScaleY};
        params.nearZ = nearZ;
        params.farZ = farZ;
        params.aspectRatio = float(color->getW()) / float(color->getH());
        params.invertedDepth = invertedDepth.value_or(false);
        capture->submit(params, {
          {"col", color.get()}, {"dalb", albedo.get()},
          {"salb", specularAlbedo.get()}, {"nrm", normal.get()},
          {"rgh", roughness.get()}, {hwDepth ? "hwz" : "z", depth.get()},
          {"mvb", motionBack.get()}, {"exposure", exposureImage.get()}
        });
      }
    #endif

      // Exposure is applied only to color inputs. A set-but-NaN value is treated as unset (sanity
      // check), so the autoexposure runs whenever no valid exposure was provided for a color input.
      const bool hasExposure = exposureImage || (exposure.has_value() && !math::isnan(exposure.value()));

      // Initialize the progress state
      Ref<Progress> progress;
      if (progressFunc)
      {
        // Each tile is processed by one of the instances, whose graphs have the same amount of work
        size_t workAmount = instances[0].graph->getWorkAmount() * tileCountH * tileCountW;
        if (hdr && !hasExposure)
          workAmount += autoexposure->getWorkAmount();
        if (outputTemp)
          workAmount += imageCopy->getWorkAmount();

        progress = makeRef<Progress>(progressFunc, progressUserPtr, workAmount);
      }

      // Set the exposure. It is applied only to color inputs; for other inputs the scale is always 1.
      if (hdr)
      {
        if (hasExposure)
        {
          // User-provided exposure: if it is an image, the input embedding reads it directly instead
          transferFunc->setExposure(exposure.value_or(1.f));
        }
        else
        {
          // Autoexposure is recomputed every frame and smoothed over time (matching the PyTorch
          // reference): the first frame, and the first one after a user-provided exposure, uses the
          // raw value, later frames blend 5% of the new brightness into the previous smoothed value.
          // The smoothed result persists in the autoexposure destination across frames, which the
          // transfer function reads by pointer.
          autoexposure->setSmoothing(prevAutoexposure ? 0.05f : 1.f);
          autoexposure->setSrc(color);
          autoexposure->submit(progress);
          device->submitBarrier();
          transferFunc->setExposure(autoexposure->getDstPtr());
        }
      }
      else
      {
        transferFunc->setExposure(1);
      }

      // Set the input and output
      for (auto& instance : instances)
      {
        instance.inputEmbed->setSrc(color, albedo, specularAlbedo, normal, roughness, motionBack,
                                    hdr ? exposureImage : nullptr);
        // Pyramid downsampler input: the original linear-space color image.
        instance.inputPyramid->setColor(color);
        // The finest OutputFilter writes the output image directly. Like the inputs, the image is
        // only a binding: setting one of the same size and format does not re-run init(), which
        // wires it, so it is wired again at every execution.
        instance.outputFilter0->setDstImage(output);

        if (temporal)
        {
          // Per-frame resample params: the low-res AOVs/color are resampled and unjittered to the
          // (possibly higher) output resolution. invScale = low-res/high-res ratio per axis. On
          // frame 0 there is no history to warp, so motion scale, accumulation scale, and the
          // disocclusion threshold are all zeroed.
          const float invScaleX = float(color->getW()) / float(W);
          const float invScaleY = float(color->getH()) / float(H);
          const float frameMotionScaleX    = frameIndex != 0 ? motionScaleX : 0.f;
          const float frameMotionScaleY    = frameIndex != 0 ? motionScaleY : 0.f;
          const float frameAccumScale      = frameIndex != 0 ? accumScale : 0.f;
          const float frameDisoccThreshold = frameIndex != 0 ? disoccThreshold : 0.f;

          instance.inputEmbed->setResample(jitterX, jitterY, invScaleX, invScaleY,
                                           frameMotionScaleX, frameMotionScaleY);
          instance.inputPyramid->setResample(jitterX, jitterY, invScaleX, invScaleY);
          instance.inputPyramid->setAccumScale(frameAccumScale);

          // Disocclusion op: per-frame images, ping-pong dilated-depth history, and params. The
          // read/write depth buffers swap each frame (read = last frame's dilated depth; write =
          // this frame's). Near/far planes and depth direction are used only with hardware depth,
          // for which they are always set.
          instance.disocclusionOp->setSrc(motionBack, depth);
          const bool even = (frameIndex % 2 == 0);
          instance.disocclusionOp->setDilatedDepth(even ? instance.prevDepthA : instance.prevDepthB,
                                                   even ? instance.prevDepthB : instance.prevDepthA);
          instance.disocclusionOp->setParams(jitterX, jitterY, prevJitterX, prevJitterY,
                                             nearZ.value_or(0.f), farZ.value_or(0.f),
                                             invertedDepth.value_or(false),
                                             frameMotionScaleX, frameMotionScaleY,
                                             frameDisoccThreshold);

          // Zero the history before the first frame (reproduces initial history with no kernel branch).
          if (frameIndex == 0)
          {
            Engine* engine = instance.graph->getEngine();
            engine->submitMemset(instance.historyOutput->getPtr(), 0, instance.historyOutput->getByteSize());
            engine->submitMemset(instance.historyHidden->getPtr(), 0, instance.historyHidden->getByteSize());
            engine->submitMemset(instance.prevDepthA->getPtr(), 0, instance.prevDepthA->getByteSize());
            engine->submitMemset(instance.prevDepthB->getPtr(), 0, instance.prevDepthB->getByteSize());
          }
        }
      }

      // Iterate over the tiles
      int tileIndex = 0;

      for (int i = 0; i < tileCountH; ++i)
      {
        const int h = i * (tileH - (2*tileOverlap+tilePadH)); // input tile position (including overlaps)
        //const int overlapBeginH = i > 0            ? tileOverlap : 0; // overlap on the top
        //const int overlapEndH   = i < tileCountH-1 ? tileOverlap+tilePadH : 0; // overlap on the bottom
        const int tileH1 = min(H - h, tileH); // input tile size (including overlaps)
        //const int tileH2 = tileH1 - overlapBeginH - overlapEndH; // output tile size
        const int alignOffsetH = tileH - round_up(tileH1, minTileAlignment); // align to the bottom in the tile buffer

        for (int j = 0; j < tileCountW; ++j)
        {
          const int w = j * (tileW - (2*tileOverlap+tilePadW)); // input tile position (including overlaps)
          //const int overlapBeginW = j > 0            ? tileOverlap : 0; // overlap on the left
          //const int overlapEndW   = j < tileCountW-1 ? tileOverlap+tilePadW : 0; // overlap on the right
          const int tileW1 = min(W - w, tileW); // input tile size (including overlaps)
          //const int tileW2 = tileW1 - overlapBeginW - overlapEndW; // output tile size
          const int alignOffsetW = tileW - max(round_up(tileW1, minTileAlignment), minPaddedTileW); // align to the right in the tile buffer

          auto& instance = instances[tileIndex % device->getNumSubdevices()];

          // Set the input tile
          instance.inputEmbed->setTile(
            h, w,
            alignOffsetH, alignOffsetW,
            tileH1, tileW1);

          // Denoise the tile (graph includes the pyramid downsampler as the InputPyramid op).
          instance.graph->submit(progress);

          // Next tile
          tileIndex++;
        }
      }

      device->submitBarrier();

      // Copy the output image to the final buffer if filtering in-place
      if (outputTemp)
      {
        imageCopy->setDst(output);
        imageCopy->submit(progress);
      }

      // Advance the temporal recurrence state: this frame's jitter becomes the previous frame's for
      // the next disocclusion, the next autoexposure is smoothed only if this frame used it too, and
      // the frame index moves on (so the history is zeroed only on frame 0).
      if (temporal)
      {
        prevJitterX = jitterX;
        prevJitterY = jitterY;
        prevAutoexposure = hdr && !hasExposure;
        ++frameIndex;
      }
    }, sync);
  }

  void KPUNetFilter::init()
  {
    cleanup();
    checkParams();

    // A (re)build starts a new temporal sequence: frame 0 zeroes the history and computes the
    // autoexposure without smoothing. Per-frame param updates (jitter, near/far) don't set dirtyParam,
    // so init() is not re-run between frames and the frame index persists across the sequence.
    resetHistoryState();

    // Select the model
    Data weightsBlob = getWeights();
    auto constTensors = parseTZA(weightsBlob.ptr, weightsBlob.size);

    // Model-level constants exported alongside the temporal weights (accum_scale caps history
    // retention; disocclusion_threshold is the relative depth separation threshold).
    accumScale = 1.f;
    disoccThreshold = 0.0125f;
    if (temporal)
    {
      auto getScalarConst = [&](const char* name)
      {
        auto it = constTensors->find(name);
        if (it == constTensors->end() || !it->second ||
            it->second->getRank() != 1 || it->second->getX() != 1 ||
            it->second->getDataType() != DataType::Float32)
          throw Exception(Error::InvalidOperation,
                          std::string("invalid or corrupted weights blob: missing ") + name);
        return *static_cast<const float*>(it->second->getPtr());
      };
      accumScale      = getScalarConst("accum_scale");
      disoccThreshold = getScalarConst("disocclusion_threshold");
      if (!(accumScale >= 0.f && accumScale <= 1.f))
        throw Exception(Error::InvalidOperation,
                        "invalid or corrupted weights blob: invalid accum_scale");
      if (!(disoccThreshold > 0.f && disoccThreshold <= std::numeric_limits<float>::max()))
        throw Exception(Error::InvalidOperation,
                        "invalid or corrupted weights blob: invalid disocclusion_threshold");
    }

    // Compute final device-dependent tile alignment and overlap
    tileAlignment = lcm(minTileAlignment, device->getMinTileAlignment());
    tileOverlap = round_up(receptiveField / 2, tileAlignment);

    // Build the model
    for (int i = 0; i < device->getNumSubdevices(); ++i)
    {
      Engine* engine = device->getEngine(i);

      // We can use cached weights only for built-in weights because user weights may change!
      auto cachedConstTensors =
        userWeightsBlob ? nullptr : engine->getSubdevice()->getCachedTensors(weightsBlob.ptr);

      instances.emplace_back();
      instances.back().graph = makeRef<Graph>(engine, constTensors, cachedConstTensors);
    }

    transferFunc = newTransferFunc();

    // Try to divide the image into tiles until the memory usage gets below the specified threshold
    // and the number of tiles is a multiple of the number of subdevices
    H = output->getH();
    W = output->getW();
    tileH = round_up(H, minTileAlignment); // add minimum device-independent padding
    tileW = max(round_up(W, minTileAlignment), minPaddedTileW);
    tilePadH = tileH % tileAlignment; // increase the overlap on the bottom to align offsets
    tilePadW = tileW % tileAlignment; // increase the overlap on the right to align offsets
    tileCountH = 1;
    tileCountW = 1;

    /*
    const int minTileDim = max(4*tileOverlap, 768); // MPS has slightly different output using smaller tiles
    const int minTileH = round_up(minTileDim, tileAlignment, tilePadH);
    const int minTileW = round_up(minTileDim, tileAlignment, tilePadW);

    const int maxTileSize = (maxMemoryMB < 0) ? defaultMaxTileSize : INT_MAX;
    const size_t maxMemoryByteSize = (maxMemoryMB >= 0) ? size_t(maxMemoryMB)*1024*1024 : SIZE_MAX;

    // The tile size is computed in size_t because the product of the dimensions of a large image
    // would overflow an int
    while ((tileCountH * tileCountW) % device->getNumSubdevices() != 0 ||
           (size_t(tileH) * size_t(tileW)) > size_t(maxTileSize) ||
           !buildModel(maxMemoryByteSize))
    {
      if (tileH > minTileH && tileH > tileW)
      {
        const int newTileH = ceil_div(H + (2*tileOverlap+tilePadH) * tileCountH, tileCountH + 1);
        tileH = clamp(round_up(newTileH, tileAlignment, tilePadH), minTileH, tileH - tileAlignment);
        tileCountH = max(ceil_div(H - (2*tileOverlap+tilePadH), tileH - (2*tileOverlap+tilePadH)), 1);
      }
      else if (tileW > minTileW)
      {
        const int newTileW = ceil_div(W + (2*tileOverlap+tilePadW) * tileCountW, tileCountW + 1);
        tileW = clamp(round_up(newTileW, tileAlignment, tilePadW), minTileW, tileW - tileAlignment);
        tileCountW = max(ceil_div(W - (2*tileOverlap+tilePadW), tileW - (2*tileOverlap+tilePadW)), 1);
      }
      else
      {
        // Cannot divide further
        if (!buildModel())
          throw std::runtime_error("could not build filter model");
        break;
      }
    }
    */

    if (!buildModel())
      throw std::runtime_error("could not build filter model");

    if (device->isVerbose(2))
    {
      std::cout << "Image size: " << W << "x" << H << std::endl;
      std::cout << "Tile size : " << tileW << "x" << tileH << std::endl;
      std::cout << "Tile count: " << tileCountW << "x" << tileCountH << std::endl;
      std::cout << "In-place  : " << (inplace ? "true" : "false") << std::endl;
    }
  }

  void KPUNetFilter::cleanup()
  {
    instances.clear();
    transferFunc.reset();
    autoexposure.reset();
    imageCopy.reset();
    outputTemp.reset();
  }

  void KPUNetFilter::checkImageStorage()
  {
    const std::pair<const Image*, const char*> inputs[] = {
      {color.get(),          "color"},
      {albedo.get(),         temporal ? "diffuseAlbedo" : "albedo"},
      {specularAlbedo.get(), "specularAlbedo"},
      {normal.get(),         "normal"},
      {roughness.get(),      "roughness"},
      {depth.get(),          "depth"},
      {motionBack.get(),     "motion"},
      {exposureImage.get(),  "exposure"},
    };

    // The images must be either all textures or all buffers
    const Image* first = output.get();
    for (const auto& input : inputs)
    {
      if (!first)
        first = input.first;
      else if (input.first && input.first->isTexture() != first->isTexture())
        throw Exception(Error::InvalidOperation, "mixing buffer and texture images is not supported");
    }

    if (!output || !output->isTexture())
      return;

    const Texture* outputTexture = output->getTexture();
    if (!outputTexture->isWritable())
      throw Exception(Error::InvalidOperation, "the output texture is not writable by the device");

    for (const auto& input : inputs)
    {
      if (!input.first)
        continue;
      const Texture* texture = input.first->getTexture();
      if (!texture->isReadable())
        throw Exception(Error::InvalidOperation,
                        "input texture '" + std::string(input.second) + "' is not readable by the device");
      if (outputTexture->isSameResource(*texture))
        throw Exception(Error::InvalidOperation,
                        "input texture '" + std::string(input.second) + "' is also the output texture");
    }
  }

  void KPUNetFilter::checkParams()
  {
    if (!color && !albedo && !normal)
      throw Exception(Error::InvalidOperation, "input image not specified");
    if (!output)
      throw Exception(Error::InvalidOperation, "output image not specified");

    // Channel counts of the AOVs that are set. Color and the albedos carry radiometric data and may
    // be 1-3 channels (fewer than 3 are broadcast), while the geometric AOVs have a fixed layout.
    // The denoised image itself may have 1-4 channels; the network still sees exactly 3 (the last
    // real channel is replicated below 3, the 4th is dropped), while the recurrence, the pyramid
    // and the output filter all carry the real count.
    auto checkChannels = [](const Ref<Image>& image, const char* name, int minC, int maxC)
    {
      if (image && (image->getC() < minC || image->getC() > maxC))
        throw Exception(Error::InvalidOperation,
                        "unsupported number of channels for input image '" + std::string(name) + "'");
    };

    checkChannels(color,          "color",                                 1, 4);
    checkChannels(albedo,         temporal ? "diffuseAlbedo" : "albedo",   1, 3);
    checkChannels(specularAlbedo, "specularAlbedo",                        1, 3);
    checkChannels(normal,         "normal",                                3, 3);
    checkChannels(roughness,      "roughness",                             1, 1);
    checkChannels(depth,          "depth",                                 1, 1);
    checkChannels(motionBack,     "motion",                                3, 3);

    // The output must have as many channels as the input, which -- the input being bounded to 1-3
    // above -- also bounds the output to a supported format.
    Image* input = color ? color.get() : (albedo ? albedo.get() : normal.get());
    if (input->getC() != output->getC())
      throw Exception(Error::InvalidOperation, "input/output image channel count mismatch");

    // All input AOVs are sampled at the same coordinates, so they must all have the same resolution
    // (the output may differ: the temporal variant upscales, which is checked below).
    // The sizes are reported because the reference is simply the first image that is set, so the
    // image named here is not necessarily the odd one out.
    auto checkSize = [&](const Ref<Image>& image, const char* name)
    {
      if (image && (image->getW() != input->getW() || image->getH() != input->getH()))
        throw Exception(Error::InvalidOperation,
                        "size mismatch for input image '" + std::string(name) + "': " +
                        std::to_string(image->getW()) + "x" + std::to_string(image->getH()) +
                        ", expected " + std::to_string(input->getW()) + "x" +
                        std::to_string(input->getH()));
    };

    checkSize(color,          "color");
    checkSize(albedo,         temporal ? "diffuseAlbedo" : "albedo");
    checkSize(specularAlbedo, "specularAlbedo");
    checkSize(normal,         "normal");
    checkSize(roughness,      "roughness");
    checkSize(depth,          "depth");
    checkSize(motionBack,     "motion");

    // The output resolution must equal the input resolution -- except for the temporal variant,
    // which supports upscaling: the caller may set a higher-resolution output (the upscale factor
    // is inferred from the output/input size ratio; there is no separate filter parameter).
    constexpr int maxUpscale = 3; // maximum supported output/input resolution ratio (per axis)
    if (!temporal)
    {
      if (output->getW() != input->getW() || output->getH() != input->getH())
        throw Exception(Error::InvalidOperation, "image size mismatch");
    }
    else if (output->getW() < input->getW() || output->getH() < input->getH())
    {
      throw Exception(Error::InvalidOperation, "output image must not be smaller than the input");
    }
    else
    {
      // The temporal model is trained only up to maxUpscale; a larger output/input ratio would
      // produce incorrect results, so reject it at commit rather than run silently. Allow a
      // caller-side division rounding down to floor(out / maxUpscale) (e.g. 2560 / 3 -> 853,
      // 1280 / 3 -> 426), while still rejecting an empty input paired with a non-empty output.
      auto exceedsMaxUpscale = [](int in, int out)
      {
        return (in == 0 && out > 0) || (out / maxUpscale > in);
      };

      if (exceedsMaxUpscale(input->getW(), output->getW()) ||
          exceedsMaxUpscale(input->getH(), output->getH()))
      {
        throw Exception(Error::InvalidOperation,
                        "output resolution exceeds the maximum supported upscaling factor of " +
                        std::to_string(maxUpscale));
      }
    }

    if (directional && hdr)
      throw Exception(Error::InvalidOperation, "directional and hdr modes cannot be enabled at the same time");

    if (device->isVerbose(2))
    {
      std::cout << "Inputs:";
      if (color)  std::cout << " " << (directional ? "dir" : "col") << ":" << color->getFormat();
      if (albedo) std::cout << " " << "alb" << ":" << albedo->getFormat();
      if (normal) std::cout << " " << "nrm" << ":" << normal->getFormat();
      std::cout << std::endl;
      std::cout << "Output: " << output->getFormat() << std::endl;
    }
  }

  Data KPUNetFilter::getWeights()
  {
    // Select the model to use
    Model* model = nullptr;

    if (temporal)
    {
      // The temporal + upscaling variant uses its own model (color + auxiliary AOVs) instead of the
      // color/albedo/normal combinations below. All of its AOVs are required -- each one contributes
      // distinct input channels of the embedding, and the motion vectors feed the disocclusion op -- so an
      // incomplete set selects no model and is rejected below like any other unsupported combination.
      if (color && albedo && specularAlbedo && normal && roughness && depth && motionBack)
        model = &models.col_dsalb_nrm_rgh_z_mvzb;
    }
    else if (color)
    {
      if (!albedo && !normal)
      {
        model = directional ? &models.dir : &models.col;
      }
      else if (albedo && !normal)
      {
        model = &models.col_alb;
      }
      else if (albedo && normal)
      {
        model = cleanAux ? &models.col_calb_cnrm : &models.col_alb_nrm;
      }
    }
    else
    {
      // Auxiliary feature filtering
      if (albedo && !normal)
      {
        model = &models.alb;
      }
      else if (!albedo && normal)
      {
        model = &models.nrm;
      }
      else
      {
        throw Exception(Error::InvalidOperation, "invalid combination of input features");
      }
    }

    // Which input feature combinations are supported is a property of the graph, not of the weights,
    // so the same requirements apply when the caller supplies its own weights: those replace the
    // model's data, they do not change the input layout the graph is built for.
    // A slot with filterK == 0 holds no model (see the Model struct), so its AOV combination is not
    // supported with any weights. Selection always yields the address of a slot, so testing the
    // pointer alone never fires and an empty slot would fall through to the filter-size check
    // below, reporting a misleading error.
    if (!model || model->filterK == 0)
      throw Exception(Error::InvalidOperation, "unsupported combination of input features");

    // The graph is built for the selected model's kernel-prediction filter size. User-supplied
    // weights replace the blob but not the layout the graph is built for (see above), so this is
    // taken from the model record either way.
    if (model->filterK != 3 && model->filterK != 5)
      throw Exception(Error::InvalidOperation, "model has an unsupported kernel-prediction filter size");
    // The recurrence is only defined for the 3x3 layout (see KPUNetFeatures in core/kpunet_model.h).
    if (temporal && model->filterK != 3)
      throw Exception(Error::InvalidOperation,
                      "the temporal model requires a 3x3 kernel-prediction filter");
    modelFilterK = model->filterK;

    // Select the weights to use
    Data weightsBlob = userWeightsBlob ? userWeightsBlob : model->base;

    if (!weightsBlob)
      throw Exception(Error::InvalidOperation,
                      "filter parameter 'weights' must be set because the library has no built-in weights");

    return weightsBlob;
  }

  KPUNetFilter::UNetOutputs KPUNetFilter::addUNet(const Ref<Graph>& graph, const Ref<Op>& embed)
  {
    // Encoder level: the expansion and the projection, pooled
    ConvBlockFlags encFlags;
    encFlags.expdConv = true;
    encFlags.pool     = true;

    // Bottleneck: two spatial convolutions, the second one with a feature head
    ConvBlockFlags enc4aFlags;
    ConvBlockFlags enc4bFlags;
    enc4bFlags.feConv = true;

    // Decoder level: the expansion and the projection, and a feature head
    ConvBlockFlags decFlags;
    decFlags.expdConv = true;
    decFlags.feConv   = true;

    // Finest decoder level: the feature head takes the place of the projection, so only its features
    // are stored. Those of the temporal model are split by consumer into two compact tensors (group A
    // for the OutputFilter, group B for the InputPyramid; see core/kpunet_model.h) to halve the read
    // bandwidth of each. The temporal model is always 3x3 (asserted in KPUNetFeatures), so the group
    // sizes are fixed. The non-temporal model has no dedicated pyramid/history channels, so its
    // features are not split.
    using TemporalFeat = KPUNetFeatures<true, 3>;
    ConvBlockFlags dec0Flags;
    dec0Flags.expdConv = true;
    dec0Flags.projConv = false;
    dec0Flags.feConv   = true;
    const int dec0SplitA = temporal ? TemporalFeat::A : 0;
    const int dec0SplitB = temporal ? TemporalFeat::B : 0;

    // Encoder
    Ref<Op> x = embed;
    auto skip0 = x;
    auto skip1 = x = graph->addConvBlock("enc0", x, encFlags);
    auto skip2 = x = graph->addConvBlock("enc1", x, encFlags);
    auto skip3 = x = graph->addConvBlock("enc2", x, encFlags);
    x = graph->addConvBlock("enc3", x, encFlags);

    // Bottleneck
    UNetOutputs out;
    x = graph->addConvBlock("enc4a", x, enc4aFlags);
    out.enc4b = graph->addConvBlock("enc4b", x, enc4bFlags);

    // Decoder: a level reads the upsampled output of the level below added to the skip (dec_addX)
    out.dec3 = graph->addConvBlock("dec3", "dec_add3", out.enc4b, skip3, decFlags);
    out.dec2 = graph->addConvBlock("dec2", "dec_add2", out.dec3,  skip2, decFlags);
    out.dec1 = graph->addConvBlock("dec1", "dec_add1", out.dec2,  skip1, decFlags);
    out.dec0 = graph->addConvBlock("dec0", "dec_add0", out.dec1,  skip0, dec0Flags, dec0SplitA, dec0SplitB);

    return out;
  }

  // Tries to build the model without exceeding the specified amount of memory
  bool KPUNetFilter::buildModel(size_t maxMemoryByteSize)
  {
    // If the image size is zero, there is nothing else to do
    if (H <= 0 || W <= 0)
      return true;

    // Get the number of feature-extractor input channels (= embed.conv_a weight I).
    // Non-temporal: color/albedo/normal (each broadcast to 3). Temporal (rtvtdu) additionally has
    // specular albedo (3), roughness (1), and the derived channels disocclusion (1) + depth slope
    // (1) + resample coords (2) + motion-vector speeds (2) + previous output (3) + previous hidden
    // (4); total 26 for the full AOV set.
    // Channel counts come from the model's fe_input layout (core/kpunet_model.h), the same source the
    // InputEmbed kernel indexes with -- so the tensor and the kernel cannot disagree. The recurrent
    // model requires every AOV, so its count is fixed; otherwise it follows the images actually set.
    using In = KPUNetInput<true>; // per-AOV counts are model-independent
    int inputC = 0;
    if (temporal)
    {
      inputC = In::C; // every AOV is required (see getWeights), so the layout is fixed
    }
    else
    {
      if (color)          inputC += In::colorC; // always broadcast to 3 channels
      if (albedo)         inputC += In::albedoC;
      if (specularAlbedo) inputC += In::specularC;
      if (normal)         inputC += In::normalC;
      if (roughness)      inputC += In::roughnessC;
    }

    // Create global operations (not part of any model instance or graph)
    Ref<Autoexposure> autoexposure;
    if (hdr)
      autoexposure = device->getEngine()->newAutoexposure(color->getDesc());

    const bool snorm = directional || (!color && normal);
    TensorDims inputDims{inputC, tileH, tileW};
    size_t totalMemoryByteSize = 0;

    // Create model instances for each subdevice
    for (int instanceID = 0; instanceID < device->getNumSubdevices(); ++instanceID)
    {
      auto& instance = instances[instanceID];
      auto& graph = instance.graph;

      // Temporal recurrence: the disocclusion op runs FIRST (before the InputEmbed), producing the
      // input-res dilated motion + disocclusion mask + depth slope that the InputEmbed consumes.
      Ref<Disocclusion> disocclusionOp;
      if (temporal)
        disocclusionOp = graph->addDisocclusion("disocclusion",
                                                TensorDims{1, color->getH(), color->getW()},
                                                hwDepth);

      // Create the model graph. The pyramid is added AFTER the U-Net because the temporal variant's
      // learned color resampler and hidden-state update consume group B of dec0's predicted features.
      // This ordering is harmless for the non-temporal variant, so it is used unconditionally.
      auto inputEmbed = graph->addInputEmbed("embed", inputDims, transferFunc,
                                             hdr, snorm, color->getC(),
                                             temporal ? KPUNetFeatures<true, 3>::hiddenC : 0,
                                             temporal, disocclusionOp);
      auto unetOuts = addUNet(graph, inputEmbed);
      // The pyramid has the padded tile size, with the logical image size (H, W) replicated into the
      // padding before pooling
      auto inputPyramid = graph->addInputPyramid("pyramid", TensorDims{color->getC(), tileH, tileW},
                                                 H, W, temporal, temporal ? unetOuts.dec0 : nullptr,
                                                 inputEmbed);

      // KPU multi-scale post-processing: 5 OutputFilter ops, one per pyramid level. Each
      // consumes pyramid[lvl] + fe_conv[lvl] (the fe slot of the corresponding block).
      // Coarse-to-fine: L4 (coarsest) does filter only; L3..L1 fuse filter + learned 2x2 upsample
      // + sigmoid blend into a tensor; L0 does the same and writes the final output image (+ history).
      using TemporalFeat = KPUNetFeatures<true, 3>;
      const int filterK   = modelFilterK;
      const int upsampleC = TemporalFeat::upsampleC;
      const int blendC    = TemporalFeat::blendC;

      auto filt4 = graph->addOutputFilter("filt_L4", OutputFilterVariant::Coarsest, filterK, upsampleC, blendC,
                                          inputPyramid, 4, unetOuts.enc4b);
      auto filt3 = graph->addOutputFilter("filt_L3", OutputFilterVariant::Middle, filterK, upsampleC, blendC,
                                          inputPyramid, 3, unetOuts.dec3, filt4);
      auto filt2 = graph->addOutputFilter("filt_L2", OutputFilterVariant::Middle, filterK, upsampleC, blendC,
                                          inputPyramid, 2, unetOuts.dec2, filt3);
      auto filt1 = graph->addOutputFilter("filt_L1", OutputFilterVariant::Middle, filterK, upsampleC, blendC,
                                          inputPyramid, 1, unetOuts.dec1, filt2);
      auto filt0 = graph->addOutputFilter("filt_L0", OutputFilterVariant::Finest, filterK, upsampleC, blendC,
                                          inputPyramid, 0, unetOuts.dec0, filt1,
                                          output, /*storeHistory=*/temporal);

      // Check whether all operations in the graph are supported
      if (!graph->isSupported())
      {
        resetModel();
        return false;
      }

      // Get the scratch size of the graph
      const size_t graphScratchByteSize = round_up(graph->getScratchByteSize(), memoryAlignment);
      size_t scratchByteSize = graphScratchByteSize;

      // Allocate scratch for global operations
      if (instanceID == 0 && hdr)
        scratchByteSize = max(scratchByteSize, autoexposure->getScratchByteSize());

      scratchByteSize = round_up(scratchByteSize, memoryAlignment);

      // If doing in-place _tiled_ filtering, allocate a temporary output image
      ImageDesc outputTempDesc(output->getFormat(), W, H);
      size_t outputTempByteOffset = SIZE_MAX;
      if (instanceID == 0 && inplace && (tileCountH * tileCountW) > 1)
      {
        outputTempByteOffset = scratchByteSize;
        scratchByteSize += round_up(outputTempDesc.getByteSize(), memoryAlignment);
      }

      // Check the total memory usage
      if (instanceID == 0)
      {
        // The history tensors are owned by the filter, so the graph does not count them
        size_t privateByteSize = graph->getPrivateByteSize();
        if (temporal)
        {
          privateByteSize += disocclusionOp->getDilatedDepthDesc().getByteSize() * 2 + // ping-pong
                             inputEmbed->getWarpedPrevHiddenDesc().getByteSize() +
                             filt0->getHistoryDesc().getByteSize();
        }

        totalMemoryByteSize = (scratchByteSize + privateByteSize) +
          (graphScratchByteSize + privateByteSize) * (device->getNumSubdevices() - 1);

        if (totalMemoryByteSize > maxMemoryByteSize)
        {
          resetModel();
          return false;
        }
      }

      // Allocate the scratch buffer
      auto scratchArena = device->getSubdevice(instanceID)->newScratchArena(scratchByteSize);
      auto scratch = scratchArena->newBuffer(scratchByteSize);

      // Set the scratch buffer for the graph and the global operations
      graph->setScratch(scratch);
      if (instanceID == 0 && hdr)
      {
        autoexposure->setScratch(scratch);

        // The autoexposure result persists across frames, thus it is owned by the filter: the scratch
        // memory is shared by the filters of the device
        auto autoexposureDst = device->getEngine()->newBuffer(sizeof(float), Storage::Device);
        autoexposure->setDst(makeRef<Record<float>>(autoexposureDst));
      }

      // Finalize the network
      graph->finalize();

      // Create the temporary output image
      if (instanceID == 0 && outputTempByteOffset < SIZE_MAX)
        outputTemp = scratch->newImage(outputTempDesc, outputTempByteOffset);

      instance.inputEmbed = inputEmbed;
      instance.inputPyramid = inputPyramid;
      instance.outputFilter0 = filt0;

      if (temporal)
      {
        Engine* engine = graph->getEngine();
        instance.disocclusionOp = disocclusionOp;

        // Allocate the filter-owned history tensors (persist across frames) and wire the fixed
        // (non-per-frame) connections. Both historyOutput (written by OutputFilter L0) and
        // historyHidden (written by InputPyramid) are single-buffered: within a frame InputEmbed
        // reads them before either writer overwrites them. Dilated depth needs ping-pong because
        // Disocclusion reads a 2x2 neighborhood while writing the same pixel.
        instance.prevDepthA    = engine->newTensor(disocclusionOp->getDilatedDepthDesc());
        instance.prevDepthB    = engine->newTensor(disocclusionOp->getDilatedDepthDesc());
        instance.historyOutput = engine->newTensor(filt0->getHistoryDesc());
        instance.historyHidden = engine->newTensor(inputEmbed->getWarpedPrevHiddenDesc());

        inputEmbed->setHistory(instance.historyOutput, instance.historyHidden);
        inputPyramid->setHistoryHidden(instance.historyHidden);
        filt0->setHistory(instance.historyOutput);
      }
    }

    // Finalize the global operations
    if (hdr)
      autoexposure->finalize();
    this->autoexposure = autoexposure;

    if (outputTemp)
    {
      imageCopy = device->getEngine()->newImageCopy();
      imageCopy->setSrc(outputTemp);
      imageCopy->finalize();
    }

    // Print statistics
    if (device->isVerbose(2))
      std::cout << "Memory usage: " << totalMemoryByteSize << std::endl;

    return true;
  }

  void KPUNetFilter::resetModel()
  {
    for (auto& instance : instances)
    {
      instance.graph->clear();
      instance.inputEmbed.reset();
      instance.inputPyramid.reset();
      instance.outputFilter0.reset();
    }

    autoexposure.reset();
    imageCopy.reset();
    outputTemp.reset();
  }

OIDN_NAMESPACE_END
