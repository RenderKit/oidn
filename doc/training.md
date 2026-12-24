Training
========

The Intel Open Image Denoise source distribution includes a Python-based neural
network training toolkit (located in the `training` directory), which can be
used to train the denoising filter models with image datasets provided by the
user. This is an advanced feature of the library which usage requires some
background knowledge of machine learning and basic familiarity with deep
learning frameworks and toolkits (e.g. PyTorch or TensorFlow, TensorBoard).

The training toolkit consists of the following command-line scripts:

-   `preprocess.py`: Preprocesses training and validation datasets.

-   `train.py`: Trains a model using preprocessed datasets.

-   `infer.py`: Performs inference on a dataset using the specified training
    result.

-   `export.py`: Exports a training result to the runtime model weights format.

-   `split_exr.py`: Splits a multi-channel EXR image into multiple feature
    images.

-   `convert_image.py`: Converts a feature image to a different image format.

-   `compare_image.py`: Compares two feature images using the specified quality
    metrics.


Prerequisites
-------------

Before you can run the training toolkit you need the following prerequisites:

-   Linux (other operating systems are currently not supported)

-   Python 3.10 or later

-   [PyTorch](https://pytorch.org/) 2.9 or later

-   [TensorBoard](https://www.tensorflow.org/tensorboard) 2.4 or later

-   [NumPy](https://numpy.org/) 2.0 or later

-   [OpenImageIO](http://openimageio.org/) 2.1 or later

-   [Packaging](https://pypi.org/project/packaging/)

-   [Zstandard](https://pypi.org/project/zstandard/)

Devices
-------

Most scripts in the training toolkit support selecting what kind of device
(e.g. CPU, GPU) to use for the computations (`--device` or `--dev` option). If
multiple devices of the same kind are available (e.g. multiple GPUs), the user
can specify which one of these to use (`--device_id` or `-k` option).
Additionally, some scripts, like `train.py`, support data-parallel execution
on multiple devices for faster performance (`--num_devices` or `-n` option).

Datasets
--------

A dataset should consist of a collection of noisy and corresponding noise-free
reference images. It is possible to have more than one noisy version of the
same image in the dataset, e.g. rendered at different samples per pixel and/or
using different seeds.

The training toolkit expects to have all datasets (e.g. training, validation)
in the same parent directory (e.g. `data`). Each dataset is stored in its own
subdirectory (e.g. `train`, `valid`), which can have an arbitrary name.

The images must be stored in [OpenEXR](https://www.openexr.com/) format (`.exr`
files), and the filenames must have a specific format but the files can be
stored in an arbitrary directory structure inside the dataset directory. The
only restriction is that all versions of an image (noisy images and the
reference image) must be located in the same subdirectory. Each feature of an
image (e.g. color, albedo) must be stored in a separate image file, i.e.
multi-channel EXR image files are not supported. If you have multi-channel EXRs,
you can split them into separate images for the most common features (color,
alpha, albedo, normal, and depth) using the included `split_exr.py` tool.

An image filename must consist of a base name without dots, a suffix with the
number of samples per pixel or whether it is an input or reference/target image
(e.g. `_0128spp`, `_input`, `_target`), the feature type extension (e.g. `.col`,
`.alb`), the frame number if the image is part of a sequence (e.g. `.0001`), and
the image format extension (`.exr`). The suffix may also contain the name of an
image variant after a hyphen (e.g. `_0128spp-20x`). The exact filename format as
a regular expression is the following:

```regexp
[^.]+_(\d+spp|in|input|ref|reference|gt|target)(-[^._]+)?\.(col|sh1[xyz]|[ds]?alb|nrm|rgh|z|mv[bf]|doc[bf])(\.\d+)?\.exr
```

If the reference image is not explicitly named as such (i.e. has the number of
samples instead), the image with the most samples per pixel will be considered
the reference.

The following image features are supported:

Feature Description                               Channels     File extension
------- ----------------------------------------- ------------ -------------------------------------
`col`   color (HDR)                               3            `.col.exr` (or legacy `.hdr.exr`)
`sh1`   color (normalized L1 spherical harmonics) 3 × 3 images `.sh1x.exr`, `.sh1y.exr`, `.sh1z.exr`
`alb`   albedo                                    3            `.alb.exr`
`dalb`  diffuse albedo                            3            `.dalb.exr`
`salb`  specular albedo                           3            `.salb.exr`
`nrm`   normal                                    3            `.nrm.exr`
`rgh`   roughness                                 1            `.rgh.exr`
`z`     linear depth                              1            `.z.exr`
`mvb`   backward 2D motion vectors                2            `.mvb.exr`
`mvzb`  backward 2.5D motion vectors              3            `.mvb.exr`
`mvf`   forward 2D motion vectors                 2            `.mvf.exr`
`docb`  backward disocclusion mask                1            `.docb.exr`
`docf`  forward disocclusion mask                 1            `.docf.exr`
------- ----------------------------------------- ------------ -------------------------------------
: Image features supported by the training toolkit.

The auxiliary features must be stored as expected by the filters of the library.
The disocclusion masks contain the fraction of each pixel which is also visible
in the previous (`docb`) or the next (`docf`) frame, and are needed only for the
reference images.

The following directory tree demonstrates an example root dataset directory
(`data`) containing one dataset (`rt_train`) with HDR color and albedo
feature images:

    data
    `-- rt_train
        |-- scene1
        |   |-- view1_0001spp.alb.exr
        |   |-- view1_0001spp.col.exr
        |   |-- view1_0004spp.alb.exr
        |   |-- view1_0004spp.col.exr
        |   |-- view1_8192spp.alb.exr
        |   |-- view1_8192spp.col.exr
        |   |-- view2_0001spp.alb.exr
        |   |-- view2_0001spp.col.exr
        |   |-- view2_8192spp.alb.exr
        |   `-- view2_8192spp.col.exr
        |-- scene2_000008spp.alb.exr
        |-- scene2_000008spp.col.exr
        |-- scene2_000064spp.alb.exr
        |-- scene2_000064spp.col.exr
        |-- scene2_reference.alb.exr
        `-- scene2_reference.col.exr

Temporal models must be trained with image sequences, whose files have frame
numbers (e.g. `view1_0001spp.col.0001.exr`). The noisy sequences must have the
same frame numbers as the reference sequence. For training models which support
upscaling too, the noisy images can have a lower resolution than the reference
images. Noisy images rendered for different upscaling factors can be stored in
the same dataset as different variants.

Each frame may have metadata as well, in a JSON file which has the same name as
the images but without the feature type extension (e.g.
`view1_0001spp.0001.json`). The following optional values are supported:

-   `jitterOffset`: sub-pixel camera jitter offset of the frame (array of 2
    numbers), same as the `jitterOffset` parameter of the temporal filter

-   `motionScale`: scale applied to the motion vectors (array of 2 numbers), same
    as the `motionScale` parameter of the temporal filter

-   `exposure`: exposure scale used for tonemapping the image

The images and metadata can also be stored in ZIP packages (`.zip` files), which
are used without extracting them, as if their files were located next to the
package. The files must be stored in a package without directories, thus every
subdirectory of a dataset needs its own packages. The files of a subdirectory can
be divided into any number of packages, which can have arbitrary names, and
packaged and extracted files can be mixed freely. The same file must not be in
multiple packages, but if it exists as an extracted file too, that one is used.
Storing the files uncompressed (e.g. with `zip -0`) is recommended because these
can be read faster.

Preprocessing (preprocess.py)
-----------------------------

Training and validation datasets can be used only after preprocessing them
using the `preprocess.py` script. This will convert the specified datasets
(`--data` or `-d` option) located in the root dataset directory (`--data_dir` or
`-D` option) to a format that can be loaded more efficiently during training.
All preprocessed datasets will be stored in a root preprocessed dataset
directory (`--preproc_dir` or `-P` option).

The preprocessing script requires the set of image features to include in the
preprocessed dataset (`--aovs` or `-a` option). Only these specified features
will be available for training but it is not required to use all of them at the
same time. Thus, a single preprocessed dataset can be reused for training
multiple models with different combinations of the preprocessed features. The
diffuse and specular albedos are auxiliary features only together: both have to
be specified or neither, for preprocessing and for training alike.

By default, all input features are assumed to be noisy, including the auxiliary
features (e.g. albedo, normal), each having versions at different samples per
pixel. It is also possible to train with noise-free auxiliary features,
in which case the reference auxiliary features are used instead of the various
noisy ones (`--clean_aux` option). This improves quality significantly if the
auxiliary features used for inference will be either originally noise-free or
prefiltered with separately trained auxiliary feature denoising models. If
inference will be done only with prefiltered features, even higher quality can
be achieved by training with prefiltered features instead of the reference
ones. This can be achieved by first training the auxiliary feature models and
then specifying the list of these results when preprocessing the dataset for
the main feature (`--aux_results` option).

For example, to preprocess the training and validation datasets (`rt_train` and
`rt_valid`) with HDR color, albedo, and normal image features, the following
command can be used:

    ./preprocess.py --aovs col alb nrm --data rt_train rt_valid

For training temporal models, the number of frames used per training step must be
specified too (`--num_timesteps` or `-t` option). Image sequences are split into
subsequences of this length, and shorter sequences are skipped. The reference
images must have the `docb` feature or, if it is not specified, the `z` and
`mvzb` features. If the noisy images have multiple variants, the ones to use must
be selected with a regular expression (`--input_variant` or `-i` option); by
default only the images without a variant name are used. Example usage:

    ./preprocess.py --aovs col dalb salb nrm rgh z mvzb docb --num_timesteps 32 \
                    --data rt_temporal_train rt_temporal_valid

The images are split into tiles, the size of which can be changed (`--tile_size`
or `-T` option) but must be specified identically for training.

It is possible to preprocess the same dataset multiple times, with possibly
different combinations of features and options. The training script will use
the most suitable and most recent preprocessed version depending on the training
parameters. Datasets which were preprocessed with an incompatible version of the
training toolkit are not used, so they must be preprocessed again.

For more details about using the preprocessing script, including other options,
please have a look at the help message:

    ./preprocess.py -h

Training (train.py)
-------------------

The filters require separate trained models for each supported combination of
input features. Thus, depending on which combinations of features the user wants
to support for a particular filter, one or more models have to be trained.
Currently the library supports only models trained with the following features:

-   `RTViewportSpatialDenoise`: `col alb nrm`

-   `RTViewportTemporalDenoiseUpscale`: `col dalb salb nrm rgh z mvzb`, and
    optionally `docb`, which is used only for training

After preprocessing the datasets, it is possible to start training a model using
the `train.py` script. Similar to the preprocessing script, the input features
must be specified (could be a subset of the preprocessed features), and the
names of the training dataset and the optional validation dataset, in this order
(`--data` or `-d` option). If the `--num_timesteps`, `--tile_size`, `--clean_aux`
or `--aux_results` options were specified for preprocessing, these must be passed
identically to the training script as well. A temporal model is trained if the
number of timesteps is greater than 1.

The filter to train should be also specified (`--filter` or `-f` option), which
determines some default parameters, e.g. which transfer function has to be used:
`RT` for the viewport filters or `RTLightmap` for the lightmap filter. The
alternative is to manually specify the transfer function (`--transfer` or `-x`
option) and other filter-specific parameters, which could be useful for training
custom filters.

A model can also be trained to work without some of its auxiliary features,
which inference may then leave out. These optional features must be listed
(`--optional_aovs` option). A share of the training samples (10% by default,
`--optional_aov_prob` option) then misses a random subset of them, every
combination with the same probability, while the other samples have all
features, which the model stays optimized for. The diffuse and specular albedos
can be optional, and are missing, only together. A missing feature has the
constant value that it has in the background of the training images, where
there is no surface: no albedo (but a specular albedo of 0.5), a zero normal,
no roughness, and infinite depth. All auxiliary features can be optional except
the depth and the motion vectors of a temporal model.

Currently only a single quality mode (`--quality` or `-q` option) and network
model (`--model` or `-m` option) is available, so these do not have to be
specified.

By default, the model is trained for inference with 8-bit integer (INT8) weights
and activations. The quantization can be changed or turned off (`--quantization`
or `-Q` option) but currently only models trained with the default `int8` mode
are supported by the library.

The tool will produce a training *result*, the name of which can be either
specified (`--result` or `-r` option) or automatically generated (by default).
Each result is stored in its own subdirectory, and these are located in a common
parent directory (`--results_dir` or `-R` option). If a training result already
exists, the tool will resume training that result from the latest checkpoint.

The default training hyperparameters should work reasonably well in general,
but some adjustments might be necessary for certain datasets to attain optimal
performance, most importantly: the number of epochs (`--num_epochs` or `-e`
option), the global mini-batch size (`--batch_size` or `-b` option), and the
learning rate. The training tool uses a one-cycle learning rate schedule with
cosine annealing, which can be configured by setting the base learning rate
(`--learning_rate` or `--lr` option), the maximum learning rate
(`--max_learning_rate` or `--max_lr` option), and the fraction of the cycle
spent increasing the learning rate (`--learning_rate_warmup` or `--lr_warmup`
option). By default, the learning rates are proportional to the batch size.

Example usage:

    ./train.py --aovs col alb nrm --filter RT --data rt_train rt_valid --result rt_col_alb_nrm

The model is evaluated with the validation dataset at regular intervals
(`--num_valid_epochs` option), and checkpoints are also regularly created
(`--num_save_epochs` option) to save training progress. Also, some statistics
are logged (e.g. training and validation losses, learning rate) per epoch in the
`log` subdirectory of the result, which can be visualized with TensorBoard, e.g.:

    tensorboard --logdir results/rt_col_alb_nrm/log

The default spatial loss is a weighted sum of L1 and MS-SSIM, computed after
applying the transfer function, which can be changed too (`--spatial_loss`
option). Temporal models are trained with additional loss terms, which are
described below. The L1 terms are averaged over the color channels.

The disocclusion term is the L1 error of the pixels without valid history, with a
constant weight of `3`. The history gate term, which has a constant weight of
`0.01`, trains the model to reject the history where it is completely invalid.

The temporal term is a full-resolution reference-relative temporal L1 with a
constant weight of `2`: `2 * mean(abs(w[t] * d[t]))`. Radiance history is warped
before applying the transfer function:
`d[t] = (P(x[t]) - P(W(x[t-1]))) - (P(r[t]) - P(W(r[t-1])))`, where `x` is the
output, `r` the reference, `P` the configured transfer, and `W` the radiance
warp. `w[t]` is the weight of the history age of the pixel, described below.

A low-band temporal term adds `32 * mean(w[t] * H(z[t]))`, where
`z[t] = G(w[t] * d[t]) / max(G(w[t]), 1e-6)`. The Gaussian low-pass filter
`G` has a standard deviation of 4.5 pixels and averages white noise like a
16x16 pixel block. It runs at every pixel, so no block grid is preferred.
Filtering the signed residual lets neighboring noise cancel while preserving
coherent flicker. Dividing by the filtered weights excludes invalid taps and
taps outside the image. Each pixel then contributes with its own history weight.

`H` is a normalized Huber penalty (smooth L1) with `beta = 0.003` in the
configured transfer space. It equals `z^2 / (2 * beta)` for `abs(z) < beta`
and `abs(z) - beta / 2` otherwise. This reduces the penalty for small changes
while preserving the unit slope of L1 for large changes.

The weight is `w[t] = a[t] / R`, where `a[t]` is the history age and `R` the
length of its ramp: 8 frames, or half of the training sequence
(`--num_timesteps`), rounded down, if that is less. The age is zero in the first
frame of a sequence. In every later frame it is the age of the previous frame,
warped bilinearly with zeros outside the image and limited to `R - 1`, plus one,
multiplied by the validity of the history, which is the mask of the
disocclusion loss. Invalid history therefore starts over, partly valid history
loses a part of its age in every frame, and valid history reaches the full
weight after `R` frames. Young history is still converging, and charging its
change in full makes the model hold on to its first noisy estimates, which
slows down the recovery after a disocclusion.

The values logged as `temporal_loss` and `temporal_low_loss` include the weight
`w[t]`, but none of the logged loss terms include their constant weights.

Training is performed with mixed precision (FP16 and FP32) by default on CUDA
devices, which makes training faster and use less memory.
However, in some rare cases this might cause some convergence issues. The
training precision can be manually set to FP32 if necessary (`--precision`
option).

Inference (infer.py)
--------------------

A training result can be tested by performing inference on an image dataset
(`--data` or `-d` option) using the `infer.py` script. The dataset
does *not* have to be preprocessed. In addition to the result to use, it is
possible to specify which checkpoint to load as well (`-e` or `--num_epochs`
option). By default the latest checkpoint is loaded. Noisy images which have a
variant name are ignored.

The results of temporal models denoise the frames of each image sequence in
order, and can also upscale them by the specified factor (`--upscale` option).

The tool saves the output images in a separate directory (`--output_dir` or
`-O` option) in the requested formats (`--format` or `-F` option). It also
evaluates a set of image quality metrics (`--metric` or `-M` option), e.g. PSNR,
SSIM, for images that have reference images available. All metrics are computed
in tonemapped non-linear sRGB space. Thus, HDR images are first tonemapped
(with Naughty Dog's Filmic Tonemapper from John Hable's *Uncharted 2: HDR
Lighting* presentation) and converted to sRGB before evaluating the metrics.

Example usage:

    ./infer.py --result rt_col_alb_nrm --data rt_test --format exr png --metric ssim

The inference tool supports prefiltering of auxiliary features as well, which
can be performed by specifying the list of training results for each feature to
prefilter (`--aux_results` option).

By default the dataset must have all input features of the result. A result
trained with optional auxiliary features can also be tested without some of
them, by specifying the features that the dataset has (`--aovs` or `-a`
option). The features left out must be optional features of the result and are
not loaded. The diffuse and specular albedos can be left out only together.

Exporting Results (export.py)
-----------------------------

The training result produced by the `train.py` script cannot be immediately used
by the main library. It has to be first exported to the runtime model weights
format, a *Tensor Archive* (TZA) file. Running the `export.py` script for a
training result (and optionally a checkpoint epoch) will create a binary `.tza`
file in the directory of the result, which can be either used at runtime through
the API or it can be included in the library build by replacing one of the
built-in weights files.

Example usage:

    ./export.py --result rt_col_alb_nrm

The script can also package a training result (its latest checkpoint,
configuration, logs, and the source code it was trained with) into a ZIP file:

    ./export.py package --result rt_col_alb_nrm

Image Conversion and Comparison
-------------------------------

In addition to the already mentioned `split_exr.py` script, the toolkit contains
a few other image utilities as well.

`convert_image.py` converts a feature image to a different image format,
performing tonemapping and other transforms as well if needed. For HDR images
the exposure can be adjusted by passing a linear exposure scale (`--exposure` or
`-E` option). Example usage:

    ./convert_image.py view1_0004spp.col.exr view1_0004spp.png --exposure 2.5

The `compare_image.py` script compares two feature images (preferably having the
dataset filename format to correctly detect the feature) using the specified
image quality metrics, similar to the `infer.py` tool. Example usage:

    ./compare_image.py view1_0004spp.col.exr view1_8192spp.col.exr --exposure 2.5 --metric mse ssim
