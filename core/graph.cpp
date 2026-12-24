// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//#define OIDN_MICROBENCH 1000 // number of microbenchmark iterations

#include "graph.h"
#include "tensor_reorder.h"
#if defined(OIDN_MICROBENCH)
  #include "common/timer.h"
#endif
#if defined(OIDN_DEBUG_DUMP_TENSORS)
  #include <iomanip>
#endif

OIDN_NAMESPACE_BEGIN

  // Looks up a constant tensor by name and returns null if the weights blob does not have it, whose
  // absence the caller reports with the name of the tensor. Using operator[] would silently insert a
  // null tensor into the map.
  static Ref<Tensor> getOptionalConstTensor(const TensorMap& constTensors, const std::string& name)
  {
    auto it = constTensors.find(name);
    return (it != constTensors.end()) ? it->second : nullptr;
  }

  Graph::Graph(Engine* engine,
               const std::shared_ptr<TensorMap>& constTensors,
               const std::shared_ptr<TensorMap>& cachedConstTensors)
    : engine(engine),
      constTensors(constTensors),
      cachedConstTensors(cachedConstTensors) {}

  Ref<InputEmbed> Graph::addInputEmbed(const std::string& name,
                                       const TensorDims& srcDims,
                                       const std::shared_ptr<TransferFunction>& transferFunc,
                                       bool hdr,
                                       bool snorm,
                                       int mainC,
                                       int hiddenC,
                                       bool temporal,
                                       const Ref<Op>& disocclusionOp)
  {
    // The two chained 1x1 convolutions of the block
    const std::string weightAName = name + ".conv_a.weight";
    const std::string biasAName   = name + ".conv_a.bias";
    const std::string weightBName = name + ".conv_b.weight";
    const std::string biasBName   = name + ".conv_b.bias";
    Ref<Tensor> weightA = getOptionalConstTensor(*constTensors, weightAName);
    Ref<Tensor> biasA   = getOptionalConstTensor(*constTensors, biasAName);
    Ref<Tensor> weightB = getOptionalConstTensor(*constTensors, weightBName);
    Ref<Tensor> biasB   = getOptionalConstTensor(*constTensors, biasBName);

    if (!weightA || weightA->getRank() != 4 || weightA->getH() != 1 || weightA->getW() != 1)
      throw std::invalid_argument("missing or invalid " + weightAName);
    if (!weightB || weightB->getRank() != 4 || weightB->getH() != 1 || weightB->getW() != 1)
      throw std::invalid_argument("missing or invalid " + weightBName);
    if (!biasA || biasA->getRank() != 1)
      throw std::invalid_argument("missing or invalid " + biasAName);
    if (!biasB || biasB->getRank() != 1)
      throw std::invalid_argument("missing or invalid " + biasBName);

    Device* device = engine->getDevice();
    // Both convs run in the format of their own weights, which are float
    const DeviceTensorTraits& convTraits = device->getTensorTraits(weightA->getDataType());
    // The dst is the quantized network input, so it runs in the format of the quantized convs.
    // That is also what the O dimension of the SECOND conv's weight and bias pad to; the
    // intermediate between the two never leaves registers, so it pads to the float blocking.
    const DeviceTensorTraits& dstTraits = device->getTensorTraits(DataType::UInt8);

    TensorDesc weightADesc = {weightA->getDims(),
                              {round_up(weightA->getO(), convTraits.BC),
                               round_up(weightA->getI(), convTraits.BC), 1, 1},
                              convTraits.weightLayout,
                              convTraits.weightDataType};

    TensorDesc weightBDesc = {weightB->getDims(),
                              {round_up(weightB->getO(), dstTraits.BC),
                               round_up(weightB->getI(), convTraits.BC), 1, 1},
                              convTraits.weightLayout,
                              convTraits.weightDataType};

    // The biases are FP32 regardless of the device float format (convTraits.biasDataType): this
    // kernel accumulates in float and adds the bias before quantizing, so it always wants FP32.
    TensorDesc biasADesc = {biasA->getDims(), {round_up(biasA->getX(), convTraits.BC)},
                            TensorLayout::x, DataType::Float32};
    TensorDesc biasBDesc = {biasB->getDims(), {round_up(biasB->getX(), dstTraits.BC)},
                            TensorLayout::x, DataType::Float32};

    auto op = engine->newInputEmbed({srcDims, weightADesc, biasADesc, weightBDesc, biasBDesc,
                                     mainC, hiddenC, transferFunc, hdr, snorm, temporal});
    op->setName(name);

    // The embedding must be the first destination, which is the one the U-Net reads
    std::vector<std::shared_ptr<TensorAlloc>> srcAllocs;
    std::vector<TensorDesc> dstDescs = {op->getDstDesc()};
    if (temporal)
    {
      if (!disocclusionOp)
        throw std::invalid_argument("temporal input embedding requires a disocclusionOp");
      srcAllocs.push_back(tensorAllocs[disocclusionOp.get()].at(0));
      dstDescs.push_back(op->getWarpedPrevOutputDesc());
      dstDescs.push_back(op->getWarpedPrevHiddenDesc());
    }
    auto dstAllocs = addOp(op, srcAllocs, dstDescs);

    lazyInits.push_back([=]()
    {
      op->setDst(dstAllocs[0]->tensor);
      if (temporal)
      {
        op->setDilatedMotionDisoccSlope(srcAllocs[0]->tensor);
        op->setWarpedPrevOutput(dstAllocs[1]->tensor);
        op->setWarpedPrevHidden(dstAllocs[2]->tensor);
      }
      op->setWeightA(getFinalConstTensor(weightAName, weightA, weightADesc));
      op->setBiasA  (getFinalConstTensor(biasAName,   biasA,   biasADesc));
      op->setWeightB(getFinalConstTensor(weightBName, weightB, weightBDesc));
      op->setBiasB  (getFinalConstTensor(biasBName,   biasB,   biasBDesc));
    });

    privateByteSize += weightADesc.getByteSize() + biasADesc.getByteSize()
                     + weightBDesc.getByteSize() + biasBDesc.getByteSize();
    return op;
  }

  Ref<InputPyramid> Graph::addInputPyramid(const std::string& name, const TensorDims& srcDims,
                                           int imageH, int imageW,
                                           bool temporal, const Ref<Op>& featuresOp,
                                           const Ref<Op>& inputEmbedOp)
  {
    if (srcDims.size() != 3)
      throw std::invalid_argument("pyramid srcDims must be {C, H, W}");
    const int srcC = int(srcDims[0]); // the real image channel count the pyramid carries
    const int srcH = int(srcDims[1]);
    const int srcW = int(srcDims[2]);

    // Pyramid dims are derived from H,W padded up to the network alignment so that the
    // downstream multi-scale filter can consume pyramid[i] and fe_conv[i] (both produced at
    // the same network-aligned resolution) bit-identically with the PyTorch reference.
    // 32 = 2 (the pixel_unshuffle of the embedding) x 16 (the deepest UNet level, 2^4); must match
    // KPUNetFilter::minTileAlignment so pyramid[i] and fe_conv[i] pixel_shuffle outputs align.
    constexpr int alignment = 32;
    const int padH = round_up(srcH, alignment);
    const int padW = round_up(srcW, alignment);

    // Xe2+ 2D block loads/stores address a channel plane of a level as a surface, which must start
    // at a 64-byte aligned address and be at least 64 bytes wide. Padding the rows to 64 bytes
    // guarantees both for any level size: the planes are a whole number of rows apart.
    constexpr int rowByteAlignment = 64;

    InputPyramidDesc desc{};
    desc.imageH   = imageH;
    desc.imageW   = imageW;
    desc.temporal = temporal;
    std::vector<TensorDesc> dstDescs;
    dstDescs.reserve(5);
    for (int lvl = 0; lvl < 5; ++lvl)
    {
      const int h = padH >> lvl;
      const int w = padW >> lvl;
      const int paddedW = round_up(w, rowByteAlignment / int(sizeof(half)));
      desc.pyramidDesc[lvl] = TensorDesc{TensorDims{srcC, h, w},
                                         TensorDims{srcC, h, paddedW},
                                         TensorLayout::chw,
                                         DataType::Float16};
      dstDescs.push_back(desc.pyramidDesc[lvl]);
    }

    // Temporal: the learned upsample reads group B of the split predicted features of dec0
    // (featuresOp, a ConvBlock without an output, whose last alloc slot it is), and the history blend
    // reads the warped previous output and hidden state (the last two alloc slots of inputEmbedOp).
    std::shared_ptr<TensorAlloc> featuresAlloc, warpedPrevOutputAlloc, warpedPrevHiddenAlloc;
    if (temporal)
    {
      if (!featuresOp || !inputEmbedOp)
        throw std::invalid_argument("temporal pyramid requires a featuresOp and an inputEmbedOp");
      const auto& featuresAllocs = tensorAllocs[featuresOp.get()];
      featuresAlloc = featuresAllocs.at(featuresAllocs.size() - 1);
      desc.featuresDesc = featuresAlloc->desc;
      const auto& inputEmbedAllocs = tensorAllocs[inputEmbedOp.get()];
      warpedPrevOutputAlloc = inputEmbedAllocs.at(1);
      warpedPrevHiddenAlloc = inputEmbedAllocs.at(2);
    }

    auto op = engine->newInputPyramid(desc);
    op->setName(name);

    // Register the op with 5 destination tensors, each getting a normal arena alloc with its own
    // consumer-inferred lifetime. The temporal sources are the allocs the pyramid actually reads
    // (resolved above) -- passing the specific allocs extends their lifetimes correctly, without
    // defaulting to the slot-0 outputs of the producer ops.
    std::vector<std::shared_ptr<TensorAlloc>> srcAllocs;
    if (temporal)
      srcAllocs = {featuresAlloc, warpedPrevOutputAlloc, warpedPrevHiddenAlloc};
    auto dstAllocs = addOp(op, srcAllocs, dstDescs);

    lazyInits.push_back([=]()
    {
      for (int lvl = 0; lvl < 5; ++lvl)
        op->setPyramid(lvl, dstAllocs[lvl]->tensor);
      if (temporal)
      {
        op->setFeatures(featuresAlloc->tensor);
        op->setWarpedPrevOutput(warpedPrevOutputAlloc->tensor);
        op->setWarpedPrevHidden(warpedPrevHiddenAlloc->tensor);
      }
    });

    return op;
  }

  Ref<Disocclusion> Graph::addDisocclusion(const std::string& name, const TensorDims& srcDims,
                                           bool hwDepth)
  {
    if (srcDims.size() != 3)
      throw std::invalid_argument("disocclusion srcDims must be {C, H, W}");
    const int H = int(srcDims[1]);
    const int W = int(srcDims[2]);

    // Pad the row pitch to the 16-column SIMD width so each work-item's block store stays in bounds.
    const int paddedW = round_up(W, 16);

    DisocclusionDesc desc{};
    desc.dilatedMotionDisoccSlopeDesc = TensorDesc{TensorDims{4, H, W}, TensorDims{4, H, paddedW},
                                                   TensorLayout::hwc, DataType::Float16};
    desc.dilatedDepthDesc             = TensorDesc{TensorDims{1, H, W}, TensorDims{1, H, paddedW},
                                                   TensorLayout::chw, DataType::Float32};
    desc.hwDepth                      = hwDepth;

    auto op = engine->newDisocclusion(desc);
    op->setName(name);

    // The dilated depth persists across frames, so it must not be in the arena: the filter allocates
    // its ping-pong tensors (from the op's desc) and sets them via the op's setter
    auto dstAlloc = addOp(op, {}, desc.dilatedMotionDisoccSlopeDesc);

    lazyInits.push_back([=]()
    {
      op->setDilatedMotionDisoccSlope(dstAlloc->tensor);
    });

    return op;
  }

  Ref<OutputFilter> Graph::addOutputFilter(const std::string& name,
                                           OutputFilterVariant variant,
                                           int filterK, int upsampleC, int blendC,
                                           const Ref<Op>& pyramidOp, int pyramidLevel,
                                           const Ref<Op>& featuresOp,
                                           const Ref<Op>& coarseOp,
                                           const Ref<Image>& dstImage,
                                           bool storeHistory)
  {
    // Resolve source allocs from tensorAllocs.
    //   pyramidOp  -> InputPyramid: multi-output, level `pyramidLevel` is one of its 5 dsts
    //   featuresOp -> ConvBlock:    the standard variant has 2 slots {uint8, E3M4 features} so the
    //                               features are at size()-1. The temporal Finest (storeHistory) reads
    //                               the SPLIT features of dec0, whose consumer-A group is alloc 0 (the
    //                               pyramid reads group B = the last alloc); pick slot 0 for that case.
    //   coarseOp   -> OutputFilter (Coarsest/Middle): single dst at slot 0
    auto pyramidAlloc  = tensorAllocs[pyramidOp.get()].at(pyramidLevel);
    const auto& featuresAllocs = tensorAllocs[featuresOp.get()];
    auto featuresAlloc = storeHistory ? featuresAllocs.at(0)
                                      : featuresAllocs.at(featuresAllocs.size() - 1);
    std::shared_ptr<TensorAlloc> coarseAlloc;
    if (variant != OutputFilterVariant::Coarsest)
    {
      if (!coarseOp)
        throw std::invalid_argument("middle/finest output filter requires a coarseOp");
      coarseAlloc = tensorAllocs[coarseOp.get()].at(0);
    }

    OutputFilterDesc desc{};
    desc.variant      = variant;
    desc.filterK      = filterK;
    desc.upsampleC    = upsampleC;
    desc.blendC       = blendC;
    desc.fineDesc     = pyramidAlloc->desc;
    desc.featuresDesc = featuresAlloc->desc;
    if (coarseAlloc) desc.coarseDesc = coarseAlloc->desc;

    if (variant == OutputFilterVariant::Finest)
    {
      if (!dstImage)
        throw std::invalid_argument("finest output filter requires a dstImage");
      desc.dstImageDesc = dstImage->getDesc();

      // Full recurrence: store the unclamped output in a 4ch HWC FP16 history tensor (8 B/px) at
      // output resolution; the hidden history is written directly by InputPyramid.
      if (storeHistory)
      {
        const auto& fd = pyramidAlloc->desc; // fine level == output res
        const int outH = int(fd.getH());
        const int outW = int(fd.getW());
        const int paddedW = round_up(outW, 16);
        desc.storeHistory = true;
        desc.historyDesc  = TensorDesc{TensorDims{4, outH, outW}, TensorDims{4, outH, paddedW},
                                       TensorLayout::hwc, DataType::Float16};
      }
    }
    else
    {
      // Filtered tensor desc: same shape as the pyramid level (chw FP16).
      const auto& pd = pyramidAlloc->desc;
      desc.dstDesc = TensorDesc{pd.dims, pd.paddedDims,
                                TensorLayout::chw, DataType::Float16};
    }

    auto op = engine->newOutputFilter(desc);
    op->setName(name);

    // Sources are specific allocs of multi-output producers: the consumed pyramid level, the fe_conv
    // features slot this filter reads, and (blending levels) the coarse level upsampled from. Passed
    // as explicit Srcs so each one's lifetime is extended (not the producer op's slot-0 default).
    std::vector<std::shared_ptr<TensorAlloc>> srcAllocs{pyramidAlloc, featuresAlloc};
    if (coarseAlloc) srcAllocs.push_back(coarseAlloc);

    // The Finest variant writes the output image directly (no dst tensor); the other levels produce
    // one filtered tensor consumed by the next-finer level.
    std::shared_ptr<TensorAlloc> dstAlloc;
    if (variant != OutputFilterVariant::Finest)
      dstAlloc = addOp(op, srcAllocs, desc.dstDesc);
    else
      addOp(op, srcAllocs);

    lazyInits.push_back([=]()
    {
      op->setFine(pyramidAlloc->tensor);
      op->setFeatures(featuresAlloc->tensor);
      if (coarseAlloc) op->setCoarse(coarseAlloc->tensor);
      if (variant == OutputFilterVariant::Finest)
        op->setDstImage(dstImage);
      else
        op->setDst(dstAlloc->tensor);
    });

    return op;
  }

  Graph::ModelConv Graph::getModelConv(const std::string& name, int K, const TensorDesc& srcDesc)
  {
    ModelConv conv;
    conv.name = name;
    const Ref<Tensor> weight = conv.params.weight = getOptionalConstTensor(*constTensors, name + ".weight");
    const Ref<Tensor> scale  = conv.params.scale  = getOptionalConstTensor(*constTensors, name + ".scale");
    const Ref<Tensor> bias   = conv.params.bias   = getOptionalConstTensor(*constTensors, name + ".bias");

    if (!weight || weight->getRank() != 4 ||
        weight->getH() != K || weight->getW() != K || weight->getI() != srcDesc.getC())
      throw std::invalid_argument("missing or invalid " + name + ".weight");
    const int OC = weight->getO();
    if (scale && (scale->getRank() != 1 || scale->getX() != OC))
      throw std::invalid_argument("invalid " + name + ".scale");
    if (!bias || bias->getRank() != 1 || bias->getX() != OC)
      throw std::invalid_argument("missing or invalid " + name + ".bias");

    const DeviceTensorTraits& traits = engine->getDevice()->getTensorTraits(weight->getDataType());
    const int paddedOC = round_up(OC, traits.BC);
    ConvDesc& desc = conv.finalDesc;
    desc.srcDesc     = srcDesc;
    desc.weightDesc  = {weight->getDims(),
                        TensorDims{paddedOC, srcDesc.getPaddedC(), K, K},
                        traits.weightLayout,
                        traits.weightDataType};
    if (scale)
      desc.scaleDesc = {scale->getDims(), {paddedOC}, TensorLayout::x, DataType::Float32};
    desc.biasDesc    = {bias->getDims(),  {paddedOC}, TensorLayout::x, traits.biasDataType};
    return conv;
  }

  ConvParams Graph::getFinalConvParams(const ModelConv& conv)
  {
    const ConvDesc& desc = conv.finalDesc;
    ConvParams params;
    params.weight  = getFinalConstTensor(conv.name + ".weight", conv.params.weight, desc.weightDesc);
    if (conv.params.scale)
      params.scale = getFinalConstTensor(conv.name + ".scale",  conv.params.scale,  desc.scaleDesc);
    params.bias    = getFinalConstTensor(conv.name + ".bias",   conv.params.bias,   desc.biasDesc);
    return params;
  }

  Ref<Tensor> Graph::getFinalConstTensor(const std::string& name, const Ref<Tensor>& src,
                                         const TensorDesc& desc)
  {
    Ref<Tensor> dst = getCachedConstTensor(name, desc);
    if (!dst)
    {
      dst = makeRef<HostTensor>(desc);
      if (src->getRank() == 4)
        reorderWeight(*src, *dst);
      else
        reorderBias(*src, *dst); // 1D padded copy: scales have the semantics of biases
      if (engine->getDevice()->needWeightAndBiasOnDevice())
        dst = dst->toDevice(engine);
      setCachedConstTensor(name, dst);
    }
    return dst;
  }

  Ref<ConvBlock> Graph::addConvBlock(const std::string& name,
                                     const Ref<Op>& srcOp,
                                     const ConvBlockFlags& flags,
                                     int feConvSplitA,
                                     int feConvSplitB)
  {
    return addConvBlock(name, "", nullptr, srcOp, flags, feConvSplitA, feConvSplitB);
  }

  Ref<ConvBlock> Graph::addConvBlock(const std::string& name,
                                     const std::string& addName,
                                     const Ref<Op>& upSrcOp,
                                     const Ref<Op>& srcOp,
                                     const ConvBlockFlags& flags,
                                     int feConvSplitA,
                                     int feConvSplitB)
  {
    if ((upSrcOp != nullptr) != !addName.empty())
      throw std::invalid_argument("block " + name + " needs both the upsampled source and its addition");

    // The sources: the upsampled one, if any, is added to src
    std::shared_ptr<TensorAlloc> upSrcAlloc = upSrcOp ? tensorAllocs[upSrcOp.get()][0] : nullptr;
    auto srcAlloc = tensorAllocs[srcOp.get()][0];
    const TensorDesc srcDesc = srcAlloc->desc;

    // The added sources share the quantization scale of their sum: their scales in its units are 1
    if (upSrcAlloc)
    {
      for (const std::string& scaleName : {addName + ".up_scale", addName + ".skip_scale"})
      {
        const Ref<Tensor> scale = getOptionalConstTensor(*constTensors, scaleName);
        if (!scale || scale->getRank() != 1 || scale->getX() != 1 ||
            scale->getDataType() != DataType::Float32)
          throw std::invalid_argument("missing or invalid " + scaleName);
        if (*static_cast<const float*>(scale->getPtr()) != 1.f)
          throw std::invalid_argument("unsupported " + scaleName + ": the scale must be 1");
      }
    }

    // The convolutions: each pointwise one reads the output of the previous one
    const bool hasProjConv = flags.expdConv && flags.projConv;
    const ModelConv spatConv = getModelConv(name + ".spat_conv", 3, srcDesc);
    const ModelConv* lastConv = &spatConv;
    const auto getPwConv = [&](const std::string& convName)
    {
      return getModelConv(name + convName, 1, lastConv->finalDesc.getDstDesc());
    };

    ModelConv expdConv, projConv, feConv;
    float projConvResScale = 0.f;
    if (flags.expdConv)
    {
      expdConv = getPwConv(".expd_conv");
      lastConv = &expdConv;
    }
    if (hasProjConv)
    {
      projConv = getPwConv(".proj_conv");
      lastConv = &projConv;

      // The output of the spatial convolution is added scaled by this factor
      const std::string scaleName = projConv.name + ".residual_scale";
      const Ref<Tensor> scale = getOptionalConstTensor(*constTensors, scaleName);
      if (!scale || scale->getRank() != 1 || scale->getX() != 1 ||
          scale->getDataType() != DataType::Float32)
        throw std::invalid_argument("missing or invalid " + scaleName);
      projConvResScale = *static_cast<const float*>(scale->getPtr());
      if (!(projConvResScale > 0.f) || !std::isfinite(projConvResScale))
        throw std::invalid_argument("invalid " + scaleName);
    }
    if (flags.feConv)
      feConv = getPwConv(".fe_conv");

    ConvBlockDesc desc{};
    if (upSrcAlloc)
      desc.upSrcDesc      = upSrcAlloc->desc;
    desc.spatConvDesc     = spatConv.finalDesc;
    desc.expdConvDesc     = expdConv.finalDesc;
    desc.projConvDesc     = projConv.finalDesc;
    desc.projConvResScale = projConvResScale;
    desc.feConvDesc       = feConv.finalDesc;
    desc.feConvSplitA     = feConvSplitA;
    desc.feConvSplitB     = feConvSplitB;
    desc.pool             = flags.pool;

    // The op does not know its name: add it to the errors of an invalid or unsupported block
    Ref<ConvBlock> op;
    try
    {
      op = engine->newConvBlock(desc);
    }
    catch (const std::invalid_argument& e)
    {
      throw std::invalid_argument("block " + name + ": " + e.what());
    }
    op->setName(name);

    // The destinations: the output of the block, if it has one, then the features, which are two
    // tensors if split. Consumers pick theirs by its position (see addInputPyramid, addOutputFilter).
    std::vector<TensorDesc> dstDescs;
    if (op->hasDst())
      dstDescs.push_back(op->getDstDesc());
    if (op->hasFeConv())
      dstDescs.push_back(op->getFeConvDstDesc());
    if (op->hasFeConvSplit())
      dstDescs.push_back(op->getFeConvDstBDesc());
    std::vector<std::shared_ptr<TensorAlloc>> srcAllocs;
    if (upSrcAlloc)
      srcAllocs.push_back(upSrcAlloc);
    srcAllocs.push_back(srcAlloc);
    auto dstAllocs = addOp(op, srcAllocs, dstDescs);
    std::shared_ptr<TensorAlloc> dstAlloc        = op->hasDst()         ? dstAllocs[0] : nullptr;
    std::shared_ptr<TensorAlloc> feConvDstAlloc  = op->hasFeConv()      ? dstAllocs[op->hasDst() ? 1 : 0]
                                                                        : nullptr;
    std::shared_ptr<TensorAlloc> feConvDstBAlloc = op->hasFeConvSplit() ? dstAllocs.back() : nullptr;

    lazyInits.push_back([=]()
    {
      op->setSrc(srcAlloc->tensor);
      if (upSrcAlloc)
        op->setUpSrc(upSrcAlloc->tensor);
      if (dstAlloc)
        op->setDst(dstAlloc->tensor);
      if (feConvDstAlloc)
        op->setFeConvDst(feConvDstAlloc->tensor);
      if (feConvDstBAlloc)
        op->setFeConvDstB(feConvDstBAlloc->tensor);

      op->setSpatConv(getFinalConvParams(spatConv));
      if (op->hasExpdConv())
        op->setExpdConv(getFinalConvParams(expdConv));
      if (op->hasProjConv())
        op->setProjConv(getFinalConvParams(projConv));
      if (op->hasFeConv())
        op->setFeConv(getFinalConvParams(feConv));
    });

    privateByteSize += spatConv.getByteSize() + expdConv.getByteSize() + projConv.getByteSize() +
                       feConv.getByteSize();
    return op;
  }

  void Graph::addOp(const Ref<Op>& op,
                    const std::vector<std::shared_ptr<TensorAlloc>>& srcAllocs,
                    bool concatSrcs)
  {
    if (finalized)
      throw std::logic_error("graph cannot be changed after finalization");

    const int opID = int(ops.size());

    // Extend each source alloc's lifetime to this op.
    std::vector<int> srcAllocIDs;
    srcAllocIDs.reserve(srcAllocs.size());
    for (const auto& srcAlloc : srcAllocs)
      srcAllocIDs.push_back(srcAlloc->id);
    tensorScratchPlanner.addDepAllocs(opID, srcAllocIDs, concatSrcs);

    ops.push_back(op);
    workAmount += op->getWorkAmount();
    dirty = true;
  }

  std::shared_ptr<Graph::TensorAlloc> Graph::addOp(
                                        const Ref<Op>& op,
                                        const std::vector<std::shared_ptr<TensorAlloc>>& srcAllocs,
                                        const TensorDesc& dstDesc,
                                        bool concatSrcs)
  {
    const int opID = int(ops.size());

    // Create a tensor allocation record for the destination of the operation
    const auto dstByteSizeAndAlignment =
      engine->getBufferByteSizeAndAlignment(dstDesc.getByteSize(), Storage::Device);
    const int dstAllocID = tensorScratchPlanner.newAlloc(opID, dstByteSizeAndAlignment);
    auto dstAlloc = std::make_shared<TensorAlloc>(dstDesc, dstAllocID);
    tensorAllocs[op.get()] = {dstAlloc};

    addOp(op, srcAllocs, concatSrcs);
    return dstAlloc;
  }

  std::vector<std::shared_ptr<Graph::TensorAlloc>> Graph::addOp(
                                        const Ref<Op>& op,
                                        const std::vector<std::shared_ptr<TensorAlloc>>& srcAllocs,
                                        const std::vector<TensorDesc>& dstDescs)
  {
    const int opID = int(ops.size());

    // One arena alloc per dst tensor; each has its own consumer-inferred lifetime.
    std::vector<std::shared_ptr<TensorAlloc>> dstAllocs;
    dstAllocs.reserve(dstDescs.size());
    for (const auto& dstDesc : dstDescs)
    {
      const auto byteSizeAndAlignment =
        engine->getBufferByteSizeAndAlignment(dstDesc.getByteSize(), Storage::Device);
      const int allocID = tensorScratchPlanner.newAlloc(opID, byteSizeAndAlignment);
      dstAllocs.push_back(std::make_shared<TensorAlloc>(dstDesc, allocID));
    }
    tensorAllocs[op.get()] = dstAllocs;

    addOp(op, srcAllocs, /*concatSrcs=*/false);
    return dstAllocs;
  }

  void Graph::planAllocs()
  {
    tensorScratchPlanner.commit();

    // Compute the size of the operation scratch
    size_t opScratchByteSize = 0;
    for (const auto& op : ops)
      opScratchByteSize = max(opScratchByteSize, op->getScratchByteSize());
    opScratchByteSize = round_up(opScratchByteSize, tensorScratchPlanner.getByteAlignment());

    // Compute the size of the tensor scratch
    tensorScratchByteOffset = opScratchByteSize;
    size_t tensorScratchByteSize = round_up(tensorScratchPlanner.getByteSize(), memoryAlignment);

    // Compute the total scratch size
    scratchByteSize = opScratchByteSize + tensorScratchByteSize;

    dirty = false;
  }

  bool Graph::isSupported() const
  {
    for (const auto& opTensorAllocsPair : tensorAllocs)
      for (const auto& alloc : opTensorAllocsPair.second)
        if (!engine->isSupported(alloc->desc))
          return false;

    for (const auto& op : ops)
      if (!op->isSupported())
        return false;

    return true;
  }

  size_t Graph::getScratchByteSize()
  {
    if (dirty)
      planAllocs();
    return scratchByteSize;
  }

  void Graph::setScratch(const Ref<Buffer>& scratch)
  {
    if (scratch->getByteSize() < getScratchByteSize())
      throw std::invalid_argument("graph scratch buffer is too small");
    this->scratch = scratch;
  }

  void Graph::cleanup()
  {
    lazyInits.clear();
    tensorAllocs.clear();
    tensorScratchPlanner.clear();
  }

  void Graph::clear()
  {
    if (finalized)
      throw std::logic_error("graph cannot be cleared after finalization");

    cleanup();
    ops.clear();
    scratch.reset();
    scratchByteSize = 0;
    privateByteSize = 0;
    workAmount = 0;
    tensorScratchByteOffset = 0;
    dirty = false;
  }

  void Graph::finalize()
  {
    if (dirty)
      planAllocs();

    for (const auto& opTensorAllocsPair : tensorAllocs)
    {
      for (auto& alloc : opTensorAllocsPair.second)
      {
        const size_t byteOffset = tensorScratchPlanner.getAllocByteOffset(alloc->id);
        alloc->tensor = scratch->newTensor(alloc->desc, tensorScratchByteOffset + byteOffset);
      }
    }

    for (auto& lazyInit : lazyInits)
      lazyInit();

    for (auto& op : ops)
    {
      op->setScratch(scratch);
      op->finalize();
    }

    cleanup();
    constTensors.reset();
    cachedConstTensors.reset();

    finalized = true;
  }

  void Graph::submit(const Ref<Progress>& progress)
  {
    if (!finalized)
      throw std::logic_error("graph not finalized");

  #if defined(OIDN_MICROBENCH)
    double totalTime = 0;
    std::cerr << std::endl;
    std::cerr << "op,name,msec" << std::endl;
  #endif

    for (size_t i = 0; i < ops.size(); ++i)
    {
      ops[i]->submit(progress);

    #if defined(OIDN_MICROBENCH)
      engine->wait();
      const int numRuns = OIDN_MICROBENCH;
      Timer timer;
      for (int j = 0; j < numRuns; ++j)
        ops[i]->submit(progress);
      engine->wait();
      const double time = timer.query() / numRuns;
      std::cerr << i << "," << ops[i]->getName() << "," << time * 1000 << std::endl;
      totalTime += time;
    #endif

    #if defined(OIDN_DEBUG_DUMP_TENSORS)
      engine->wait();

      Ref<Tensor> dst;

      if (auto inputEmbed = dynamicRefCast<InputEmbed>(ops[i]))
        dst = inputEmbed->getDst();
      else if (auto inputPyramid = dynamicRefCast<InputPyramid>(ops[i]))
      {
        // 5-output op: dump each level under <opName>_L<lvl>.
        for (int lvl = 0; lvl < 5; ++lvl)
          inputPyramid->getPyramid(lvl)->dump(ops[i]->getName() + "_L" + std::to_string(lvl));
      }
      else if (auto convBlock = dynamicRefCast<ConvBlock>(ops[i]))
        dst = convBlock->getDst();
      else if (auto outputFilter = dynamicRefCast<OutputFilter>(ops[i]))
      {
        // Only non-Finest variants have a tensor dst the harness can dump; the Finest
        // variant writes straight into the user-provided output image.
        if (outputFilter->getVariant() != OutputFilterVariant::Finest)
          dst = outputFilter->getDst();
      }

      if (dst)
      {
        const uint32_t refHash = dst->getHash();
        std::cout << std::setfill('0') << std::setw(2) << i << ": "
                  << std::hex << std::setfill('0') << std::setw(8) << refHash << std::dec
                  << " " << ops[i]->getName() << std::endl;
        dst->dump(ops[i]->getName());
      }

      // Also dump the features of a block when present, so we can validate them.
      if (auto convBlock = dynamicRefCast<ConvBlock>(ops[i]))
      {
        if (auto feConvDst = convBlock->getFeConvDst())
        {
          const uint32_t feConvHash = feConvDst->getHash();
          std::cout << std::setfill('0') << std::setw(2) << i << ": "
                    << std::hex << std::setfill('0') << std::setw(8) << feConvHash << std::dec
                    << " " << ops[i]->getName() << "_fe" << std::endl;
          feConvDst->dump(ops[i]->getName() + "_fe");
        }
        if (auto feConvDstB = convBlock->getFeConvDstB())
          feConvDstB->dump(ops[i]->getName() + "_feB");
      }
    #endif
    }

  #if defined(OIDN_MICROBENCH)
    std::cerr << ",total," << totalTime * 1000 << std::endl;
  #endif
  }

  Ref<Tensor> Graph::getCachedConstTensor(const std::string& name, const TensorDesc& desc)
  {
    if (cachedConstTensors)
    {
      auto tensorIter = cachedConstTensors->find(name);
      if (tensorIter != cachedConstTensors->end() && tensorIter->second->getDesc() == desc)
        return tensorIter->second;
    }

    return nullptr;
  }

  void Graph::setCachedConstTensor(const std::string& name, const Ref<Tensor>& tensor)
  {
    if (cachedConstTensors)
      (*cachedConstTensors)[name] = tensor;
  }

OIDN_NAMESPACE_END
