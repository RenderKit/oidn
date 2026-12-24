Overview
========

Intel Open Image Denoise is an open source library of high-performance,
high-quality denoising filters for images rendered with ray tracing.
Intel Open Image Denoise is part of the
[Intel® Rendering Toolkit](https://software.intel.com/en-us/oneapi/render-kit)
and is released under the permissive
[Apache 2.0 license](http://www.apache.org/licenses/LICENSE-2.0). It has been
recognized with a [Technical Achievement Award](https://press.oscars.org/news/14-achievements-be-honored-scientific-and-technical-awardsr)
by the Academy of Motion Picture Arts and Sciences in 2025 for its contribution
to the motion picture industry.

The purpose of Intel Open Image Denoise is to provide an open, high-quality,
efficient, and easy-to-use denoising library that allows one to significantly
reduce rendering times in ray tracing based rendering applications. It filters
out the Monte Carlo noise inherent to stochastic ray tracing methods like path
tracing, reducing the amount of necessary samples per pixel by even multiple
orders of magnitude (depending on the desired closeness to the ground truth).
A simple but flexible C/C++ API ensures that the library can be easily
integrated into most existing or new rendering solutions.

At the heart of the Intel Open Image Denoise library is a collection of
efficient deep learning based denoising filters, which were trained to handle
a wide range of samples per pixel (spp), from 1 spp to almost fully converged.
Thus it is suitable for both preview and final-frame rendering. The filters
denoise images using the noisy color (*beauty*) buffer together with auxiliary
feature buffers (e.g. albedo, normal), which help preserve as much detail as
possible. Such buffers are supported by most renderers as arbitrary output
variables (AOVs) or can be usually implemented with little effort.

Version 3 introduces a significantly improved, kernel prediction based denoising
algorithm, which delivers major improvements in both image quality and
performance. The library provides three groups of filters: *viewport* filters
for interactive and real-time rendering, *final frame* filters for offline
rendering, and a *lightmap* filter for denoising precomputed lightmaps.

Version 3 has not been released yet and is currently in the alpha stage. Only
the viewport filters are implemented so far; the final frame and lightmap
filters will be added during the alpha stage.

Although the library ships with a set of pre-trained filter models, it is not
mandatory to use these. To optimize a filter for a specific renderer, sample
count, content type, scene, etc., it is possible to train the model using the
included training toolkit and user-provided image datasets.

Intel Open Image Denoise supports a wide variety of CPUs and GPUs from different
vendors, as listed below. Currently only Intel GPUs are supported; CPU support
and support for GPUs from other vendors will be re-added before the final
release.

-   Intel® 64 architecture compatible CPUs (with at least SSE4.1)

-   ARM64 (AArch64) architecture CPUs (e.g. Apple silicon CPUs)

-   Intel Xe, Xe2, Xe3, and Xe3p architecture dedicated and integrated GPUs with
    XMX (Intel® Xe Matrix Extensions) support, including Intel® Arc™ B-Series
    Graphics, Intel® Arc™ A-Series Graphics, Intel® Arc™ Pro Series Graphics,
    Intel® Data Center GPU Flex Series, Intel® Data Center GPU Max Series (Linux
    only), and Intel® Core™ Ultra Processors (Series 2 and newer) with Intel®
    Arc™ Graphics (Xe-LPG+, Xe-HPG, Xe-HPC, Xe2-LPG, Xe2-HPG, Xe3-LPG, and
    Xe3p-XPC microarchitectures). XMX support is *required*: Intel GPUs without
    it, e.g. Xe-LP and Xe-LPG based ones, are not supported anymore

-   GPUs from other vendors, including NVIDIA, AMD, and Apple GPUs (*not*
    available yet; the supported architectures are still to be determined)

It runs on most machines ranging from laptops to workstations and compute nodes
in HPC systems. It is efficient enough to be suitable not only for offline
rendering, but, depending on the hardware used, also for interactive or even
real-time ray tracing.

Intel Open Image Denoise exploits modern instruction sets like SSE4, AVX2,
AVX-512, Intel® Advanced Matrix Extensions (Intel® AMX), and NEON on CPUs, and
Intel® Xe Matrix Extensions (Intel® XMX) on Intel GPUs.


System Requirements
-------------------

You need an Intel® 64 (with SSE4.1) architecture compatible CPU to run Intel Open
Image Denoise, and you need a 64-bit Windows or Linux operating system as well.
ARM64 architecture CPUs and macOS are not supported yet.

For Intel GPU support, please also install the latest Intel graphics drivers:

-   Windows:
    [Intel® Graphics Driver](https://www.intel.com/content/www/us/en/download-center/home.html)
    32.0.101.9261 or newer

-   Linux:
    [Intel® Graphics Compute Runtime for oneAPI Level Zero and OpenCL™ Driver](https://github.com/intel/compute-runtime)
    26.44.40734.8 or newer

Using older driver versions is *not* supported and Intel Open Image Denoise
might run with only limited capabilities, have suboptimal performance or might
be unstable. Also, Resizable BAR *must* be enabled in the BIOS for Intel
dedicated GPUs if running on Linux, and strongly recommended if running on
Windows.

Support and Contact
-------------------

Intel Open Image Denoise is under active development, and though we do our best
to guarantee stable release versions a certain number of bugs, as-yet-missing
features, inconsistencies, or any other issues are still possible. Should you
find any such issues please report them immediately via the
[Intel Open Image Denoise GitHub Issue Tracker](https://github.com/OpenImageDenoise/oidn/issues)
(or, if you should happen to have a fix for it, you can also send us a pull
request); for missing features please contact us via email at
<openimagedenoise@googlegroups.com>.

Join our [mailing list](https://groups.google.com/d/forum/openimagedenoise/) to
receive release announcements and major news regarding Intel Open Image Denoise.


Citation
--------

If you use Intel Open Image Denoise in a research publication, please cite the
project using the following BibTeX entry:

```bibtex
@misc{OpenImageDenoise,
  author = {Attila T. {\'A}fra},
  title  = {{Intel\textsuperscript{\textregistered} Open Image Denoise 3}},
  year   = {2026},
  note   = {\url{https://www.openimagedenoise.org}}
}
```