// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "input_embed.h"
#include "input_pyramid.h"
#include "output_filter.h"
#include "disocclusion.h"
#include "conv_block.h"
#include "progress.h"
#include "arena_planner.h"
#include <vector>
#include <unordered_map>

OIDN_NAMESPACE_BEGIN

  // The optional layers of a block of the U-Net, which always has the spatial convolution (see
  // core/conv_block.h)
  struct ConvBlockFlags
  {
    bool expdConv = false; // has the expansion
    bool projConv = true;  // the expansion is followed by the projection
    bool feConv   = false; // has the feature head
    bool pool     = false; // the output is 2x2 max pooled
  };

  class Graph final : public Op
  {
  public:
    Graph(Engine* engine,
          const std::shared_ptr<TensorMap>& constTensors,
          const std::shared_ptr<TensorMap>& cachedConstTensors);

    Engine* getEngine() const override { return engine; }

    // Adds the embedding block `name` of the input: its two chained 1x1 convolutions, name.conv_a
    // and name.conv_b, are fused into the op that processes the input. The dst is the quantized
    // network input, so it is in the format the quantized convolutions run in, not the one this
    // op's own (float) fused 1x1 convolutions run in. The temporal variant reads the dilated motion
    // of disocclusionOp and also outputs the warped previous output and hidden state. The history
    // tensors these are warped from are filter-owned, set via InputEmbed::setHistory.
    Ref<InputEmbed> addInputEmbed(const std::string& name,
                                  const TensorDims& srcDims,
                                  const std::shared_ptr<TransferFunction>& transferFunc,
                                  bool hdr,
                                  bool snorm,
                                  int mainC,
                                  int hiddenC,
                                  bool temporal = false,
                                  const Ref<Op>& disocclusionOp = nullptr);

    // Adds a pyramid downsampler that produces 5 chw FP16 avg-pool levels of the color image.
    // srcDims = {C, padH, padW}, while imageH and imageW are the logical (unpadded) output size
    // whose border pixels are replicated into the padding before pooling. The 5 pyramid tensors get
    // arena allocations with independent consumer-inferred lifetimes. In the temporal variant,
    // pyramid[0] is the color learned-resampled+unjittered to output res and blended with the warped
    // history (from inputEmbedOp) using group B of the predicted features of dec0 (featuresOp), which
    // also updates the hidden state in place.
    Ref<InputPyramid> addInputPyramid(const std::string& name, const TensorDims& srcDims,
                                      int imageH, int imageW,
                                      bool temporal = false,
                                      const Ref<Op>& featuresOp = nullptr,
                                      const Ref<Op>& inputEmbedOp = nullptr);

    // Adds the temporal disocclusion op (input resolution): computes the dilated motion (2ch),
    // disocclusion mask (1ch), and depth slope (1ch) consumed by the temporal InputEmbed, plus the
    // ping-pong dilated-depth history (filter-owned, set via Disocclusion::setDilatedDepth).
    // srcDims = {C, H, W} at input resolution (C is ignored). hwDepth selects hardware depth.
    Ref<Disocclusion> addDisocclusion(const std::string& name, const TensorDims& srcDims,
                                      bool hwDepth = false);

    // KPU-Net multi-scale post-processing: one output filter per pyramid level. Variant chosen
    // by the caller:
    //   * Coarsest : pyramid + features            -> filtered tensor (C, H, W)
    //   * Middle   : pyramid + features + coarseOp -> filtered tensor (C, H, W)
    //   * Finest   : pyramid + features + coarseOp -> writes directly to dstImage (+ history)
    // For Middle/Finest, coarseOp is the OutputFilter op of the next-coarser level (whose
    // output is half the spatial dims of `pyramid`).
    // filterK is the model's KxK kernel-prediction filter; upsampleC/blendC come from the model
    // (see OutputFilterDesc).
    Ref<OutputFilter> addOutputFilter(const std::string& name,
                                      OutputFilterVariant variant,
                                      int filterK, int upsampleC, int blendC,
                                      const Ref<Op>& pyramidOp, int pyramidLevel,
                                      const Ref<Op>& featuresOp,
                                      const Ref<Op>& coarseOp = nullptr,
                                      const Ref<Image>& dstImage = nullptr,
                                      bool storeHistory = false);

    // Adds the block `name` as a single op, which reads its quantized convolutions name.spat_conv,
    // name.expd_conv, name.proj_conv and name.fe_conv from the weights. The destinations of the op are
    // the output of the block, if it has one, then its features (see ConvBlock::getFeConvDst), whose
    // lifetimes follow their consumers. With feConvSplitA > 0, the features are split into two tensors
    // of feConvSplitA and feConvSplitB channels.
    Ref<ConvBlock> addConvBlock(const std::string& name,
                                const Ref<Op>& srcOp,
                                const ConvBlockFlags& flags,
                                int feConvSplitA = 0,
                                int feConvSplitB = 0);

    // Same for a block that reads the saturated sum of upSrcOp, upsampled by 2x (nearest), and srcOp,
    // which have the same channels and share the quantization scale of the sum: the scales of the
    // addition addName (addName.up_scale and addName.skip_scale, in the units of the sum) must be 1
    Ref<ConvBlock> addConvBlock(const std::string& name,
                                const std::string& addName,
                                const Ref<Op>& upSrcOp,
                                const Ref<Op>& srcOp,
                                const ConvBlockFlags& flags,
                                int feConvSplitA = 0,
                                int feConvSplitB = 0);

    bool isSupported() const override;

    size_t getScratchByteSize() override;
    void setScratch(const Ref<Buffer>& scratch) override;
    size_t getPrivateByteSize() { return privateByteSize; }

    // Returns whether the scratch memory of the graph has been lost, which happens if
    // reallocating the scratch heap fails, e.g. when running out of memory. A buffer which does
    // not need any memory legitimately has a null pointer, so it is not considered lost.
    bool isScratchLost() const
    {
      return scratch && scratch->getByteSize() > 0 && scratch->getPtr() == nullptr;
    }

    size_t getWorkAmount() const override { return workAmount; }
    void clear();
    void finalize() override;
    void submit(const Ref<Progress>& progress) override;

  private:
    // Temporary tensor allocation
    struct TensorAlloc
    {
      TensorDesc desc; // tensor descriptor
      int id;          // allocation ID used by the scratch planner

      // Set only when planning allocations
      Ref<Tensor> tensor;

      TensorAlloc(const TensorDesc& desc, int id)
        : desc(desc),
          id(id) {}
    };

    // The srcAllocs are the source tensor allocs whose lifetime must extend to the op. Callers pass
    // the specific alloc they read: an op's primary output is tensorAllocs[srcOp][0], while an op with
    // multiple outputs (the InputPyramid, the temporal InputEmbed, or the ConvBlock whose feConvDstB
    // feeds the pyramid) passes the exact slot -- so consuming a non-slot-0 output is expressed
    // directly, not worked around.
    void addOp(const Ref<Op>& op, const std::vector<std::shared_ptr<TensorAlloc>>& srcAllocs,
               bool concatSrcs = false);

    std::shared_ptr<TensorAlloc> addOp(const Ref<Op>& op,
                                       const std::vector<std::shared_ptr<TensorAlloc>>& srcAllocs,
                                       const TensorDesc& dstDesc,
                                       bool concatSrcs = false);

    // Variant for ops with multiple destination tensors (e.g. InputPyramid). Each dst gets
    // its own arena alloc with independent, consumer-inferred lifetime. Returned in input order.
    std::vector<std::shared_ptr<TensorAlloc>> addOp(const Ref<Op>& op,
                                                    const std::vector<std::shared_ptr<TensorAlloc>>& srcAllocs,
                                                    const std::vector<TensorDesc>& dstDescs);

    // A convolution of the model: its tensors as stored in the weights, and its descriptor as the device
    // runs it, whose tensors are in the layout of the device and padded to its channel blocks. Only a
    // quantized convolution has a scale.
    struct ModelConv
    {
      std::string name;   // the prefix of the names of its tensors
      ConvParams params;  // as stored in the weights
      ConvDesc finalDesc; // as the device runs it

      size_t getByteSize() const
      {
        return finalDesc.weightDesc.getByteSize() + finalDesc.scaleDesc.getByteSize() +
               finalDesc.biasDesc.getByteSize();
      }
    };

    // Returns convolution `name` of the model, which must have K x K weights and read srcDesc
    ModelConv getModelConv(const std::string& name, int K, const TensorDesc& srcDesc);

    // Returns the final parameters of a convolution of the model (see getFinalConstTensor)
    ConvParams getFinalConvParams(const ModelConv& conv);

    // Returns the constant tensor `name` reordered to its final descriptor (a weight if it has 4
    // dimensions, a scale or bias otherwise), which is done once and cached
    Ref<Tensor> getFinalConstTensor(const std::string& name, const Ref<Tensor>& src, const TensorDesc& desc);

    void planAllocs();
    void cleanup();

    Ref<Tensor> getCachedConstTensor(const std::string& name, const TensorDesc& desc);
    void setCachedConstTensor(const std::string& name, const Ref<Tensor>& tensor);

    Engine* engine;
    std::vector<Ref<Op>> ops;
    Ref<Buffer> scratch;        // scratch buffer
    size_t scratchByteSize = 0; // total size of scratch data
    size_t privateByteSize = 0; // total size of private data (e.g. constant tensors)
    size_t workAmount = 0;      // total estimated amount of work for progress monitoring
    bool dirty = false;
    bool finalized = false;

    // Used only while building the graph
    ArenaPlanner tensorScratchPlanner;  // tensor scratch allocation planner
    size_t tensorScratchByteOffset = 0; // offset of tensor data in the scratch buffer
    // One entry per op; vector holds 1 alloc for single-dst ops and N allocs for multi-dst ops.
    std::unordered_map<Op*, std::vector<std::shared_ptr<TensorAlloc>>> tensorAllocs;
    std::vector<std::function<void()>> lazyInits;  // lazy initialization for ops
    std::shared_ptr<TensorMap> constTensors;       // original weights
    std::shared_ptr<TensorMap> cachedConstTensors; // cached final weights shared with other graphs
  };

OIDN_NAMESPACE_END
