// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "filter.h"
#include "graph.h"
#include "color.h"
#include "autoexposure.h"
#include "image_copy.h"
#include "input_pyramid.h"
#include "kpunet_model.h"
#include <optional>

#if defined(OIDN_DEBUG_TEMPORAL_CAPTURE)
  #include "debug_capture.h"
#endif

OIDN_NAMESPACE_BEGIN

  // KPU-Net based denoising filter
  class KPUNetFilter : public Filter
  {
  public:
    void setData(const std::string& name, const Data& data) override;
    void updateData(const std::string& name) override;
    void setInt(const std::string& name, int value) override;
    int getInt(const std::string& name) override;
    void setFloat(const std::string& name, float value) override;
    float getFloat(const std::string& name) override;
    void setFloat2(const std::string& name, float x, float y) override;
    void getFloat2(const std::string& name, float& x, float& y) override;
    void setImage(const std::string& name, const Ref<Image>& image) override;
    void unset(const std::string& name) override;

    void commit() override;
    void execute(SyncMode sync) override;

    // Returns whether the filter has lost the scratch memory it was initialized with
    bool isScratchLost() const;

  protected:
    explicit KPUNetFilter(const Ref<Device>& device);
    virtual std::shared_ptr<TransferFunction> newTransferFunc() = 0;

    // Network constants
    // TODO: autodetect these values from the model
    static constexpr int receptiveField       = 284; // largest receptive field of the U-Net in pixels
    static constexpr int minTileAlignment     = 32;  // required spatial alignment in pixels (padding may be necessary)
                                                      // 32 = 2 (embedding pixel_unshuffle) x 16 (4 UNet pool levels)
    // Minimum padded tile width in pixels: the coarsest UNet level must be at least 2 pixels wide,
    // because Xe2+ 2D block loads/stores need rows of at least 64 bytes and a pixel takes 32
    static constexpr int minPaddedTileW       = 2 * minTileAlignment;

    static constexpr int defaultMaxTileSize   = 2160*2160; // default maximum number of pixels per tile

    // Images
    Ref<Image> color;
    Ref<Image> albedo;         // "albedo", or "diffuseAlbedo" in the temporal variant
    Ref<Image> specularAlbedo; // temporal variant only
    Ref<Image> normal;
    Ref<Image> roughness;      // temporal variant only
    Ref<Image> depth;          // temporal variant only (linear depth, or hardware depth if hwDepth)
    Ref<Image> motionBack;     // temporal variant only (2.5D backward motion vectors, 3 channels)
    Ref<Image> output;

    // Options
    //static constexpr Quality defaultQuality = Quality::High;
    //static constexpr Quality defaultQuality = Quality::Fast;
    //Quality quality = defaultQuality;
    bool hdr = false;
    bool directional = false;
    bool temporal = false; // temporal + upscaling variant (RTViewportTemporalDenoiseUpscale)
    bool hwDepth = false;  // temporal variant: the depth image is hardware depth instead of linear depth
    std::optional<bool> invertedDepth; // the hardware depth is inverted (reverse-Z); never touches dirtyParam
    // Exposure scale for color inputs, either a value or a 1x1 image; unset = automatic (autoexposure);
    // never touches dirtyParam
    std::optional<float> exposure;
    Ref<Image> exposureImage;
    // Temporal variant: per-frame execution-time params (not graph topology; never touch dirtyParam)
    float jitterX = 0.f, jitterY = 0.f;                   // sub-pixel jitter offset in low-res pixels; (0,0) = no jitter
    // Scale applied to the motion vectors read from the user's buffer, for buffers whose motion is
    // scaled differently than expected. (1,1) leaves them unchanged.
    float motionScaleX = 1.f, motionScaleY = 1.f;
    // Camera near and far planes (inf = infinite far), which must be set for hardware depth and are
    // ignored for linear depth
    std::optional<float> nearZ;
    std::optional<float> farZ;
    // Model constants read from the weights (temporal only): accumulation scale capping history
    // retention and depth separation threshold of the disocclusion mask.
    float accumScale = 1.f;
    float disoccThreshold = 0.0125f;
    // Temporal recurrence state (reset per sequence in init): frame index + previous frame's jitter
    // (fed to the disocclusion mask); frame 0 zeroes the history and does not smooth the autoexposure.
    int frameIndex = 0;
    float prevJitterX = 0.f, prevJitterY = 0.f;
    bool prevAutoexposure = false; // the previous frame of the sequence used the autoexposure
    bool resetHistory = false; // if true, the next execute() restarts the temporal sequence from frame 0
    bool cleanAux = false;
    int maxMemoryMB = -1;     // maximum memory usage limit in MBs, disabled if < 0
    int prevMaxMemoryMB = -1; // maximum memory usage limit in MBs from the previous commit

    struct Model
    {
      // Built-in weights blobs, which are null if the build does not include them (only the base one is
      // used at the moment, as there are no quality modes)
      Data base;
      Data small;
      Data large;

      // KxK kernel-prediction filter the weights were trained with. A property of the MODEL, not of
      // whether the filter is spatial or temporal -- either kind may use either size, so every model
      // must state it: there is no default. 0 marks a slot that holds no model at all.
      int filterK = 0;
    };

    struct
    {
      Model col;
      Model col_alb;
      Model col_alb_nrm;
      Model col_dsalb_nrm_rgh_z_mvzb; // temporal variant
      Model col_calb_cnrm;
      Model dir;
      Model alb;
      Model nrm;
    } models;
    Data userWeightsBlob;

  private:
    void init();
    void cleanup();
    void checkParams();
    // Checks the storage of the images, which may change without re-initializing the filter
    void checkImageStorage();
    // Resets the temporal recurrence state (frame index + previous-frame params) so the next execute
    // starts a fresh sequence at frame 0. Called on (re)init and when the resetHistory flag is set.
    void resetHistoryState();
    // Selects the weights blob for the current input features, and records the selected
    // model's kernel-prediction filter size in modelFilterK for the graph build.
    Data getWeights();

    // KxK kernel-prediction filter of the model getWeights() last selected (0 until it runs). Kept
    // here rather than derived at the point of use: it is a model property, not a consequence of the
    // filter kind, and there is no meaningful default.
    int modelFilterK = 0;

    // Output of addUNet: the blocks with a feature head, whose features the post-processing uses
    struct UNetOutputs
    {
      Ref<ConvBlock> dec0;
      Ref<ConvBlock> dec1;
      Ref<ConvBlock> dec2;
      Ref<ConvBlock> dec3;
      Ref<ConvBlock> enc4b;
    };

    // Adds the blocks of the U-Net, which reads the embedding of the input
    UNetOutputs addUNet(const Ref<Graph>& graph, const Ref<Op>& embed);
    bool buildModel(size_t maxMemoryByteSize = std::numeric_limits<size_t>::max());
    void resetModel();

    // Image dimensions
    int H = 0;             // image height
    int W = 0;             // image width
    int tileH = 0;         // tile height
    int tileW = 0;         // tile width
    int tilePadH = 0;      // tile padding in H dimension (may be required for alignment)
    int tilePadW = 0;      // tile padding in W dimension (may be required for alignment)
    int tileCountH = 1;    // number of tiles in H dimension
    int tileCountW = 1;    // number of tiles in W dimension
    int tileOverlap = 0;   // device-dependent spatial overlap between tiles in pixels
    int tileAlignment = 1; // device-dependent spatial tile offset alignment in pixels
    bool inplace = false;  // indicates whether input and output buffers overlap

    // Per-engine model instance
    struct Instance
    {
      Ref<Graph> graph;
      Ref<InputEmbed> inputEmbed;
      Ref<InputPyramid> inputPyramid;  // pyramid downsampler (color -> 5 chw FP16 levels)
      Ref<OutputFilter> outputFilter0; // finest level: writes the output image (and the output history)

      // Temporal recurrence (filter-owned tensors; the graph is agnostic to them):
      Ref<Disocclusion> disocclusionOp;   // computes dilated motion + disocc mask + depth slope (runs first)
      Ref<Tensor> historyOutput;          // history: OutputFilter L0 -> InputEmbed (next frame, 4ch HWC FP16)
      Ref<Tensor> historyHidden;          // history: InputPyramid -> InputEmbed (next frame, 4ch HWC FP16)
      Ref<Tensor> prevDepthA, prevDepthB; // history ping-pong: dilated depth (Disocclusion)
    };

    // Model
    std::vector<Instance> instances;
    std::shared_ptr<TransferFunction> transferFunc;
    Ref<Autoexposure> autoexposure;
    // In-place tiled filtering
    Ref<ImageCopy> imageCopy;
    Ref<Image> outputTemp;

  #if defined(OIDN_DEBUG_TEMPORAL_CAPTURE)
    bool captureInitialized = false;
    std::unique_ptr<DebugCapture> capture;
  #endif
  };

OIDN_NAMESPACE_END
