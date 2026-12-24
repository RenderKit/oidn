# Temporal input captures

Build with the advanced CMake option `-DOIDN_DEBUG_TEMPORAL_CAPTURE=ON`, then set
`OIDN_DEBUG_TEMPORAL_CAPTURE=N` to retain the last N executed input frames of each
temporal filter.
N must be a non-negative integer; unset or 0 disables capture. The environment is
read at the temporal filter's first commit. Invalid counts are reported at commit
time.
Non-temporal filters ignore both capture environment variables.

Set `OIDN_DEBUG_TEMPORAL_CAPTURE_PATH` to choose the dump location. Otherwise, the
current working directory at destruction is used. Releasing a filter writes each retained
sequence into its own new `oidn_capture_<hex timestamp>` directory. Directory creation
reserves the name atomically, retrying on collisions across filters or processes.
A filter that never executes writes nothing. Dump failures are logged and deferred
to the next device synchronization through the device error mechanism.
Verbosity level 2 prints one message before allocating the entire ring,
including its total size in bytes, the first frame of each new sequence,
the start and end of each dump, and each sequence's output directory.

Each filename uses its parent directory's name as the prefix, followed by the AOV
(for images) and frame number. Frame numbers retain their original zero-based
indices across the filter's lifetime. Each sequence uses only the padding needed
for its highest retained frame index. For example, a sequence containing frames
7 through 42 uses two digits:

```text
oidn_capture_3f9677e7c33aec/
  oidn_capture_3f9677e7c33aec.col.07.exr
  oidn_capture_3f9677e7c33aec.dalb.07.exr
  oidn_capture_3f9677e7c33aec.salb.07.exr
  oidn_capture_3f9677e7c33aec.nrm.07.exr
  oidn_capture_3f9677e7c33aec.rgh.07.exr
  oidn_capture_3f9677e7c33aec.z.07.exr
  oidn_capture_3f9677e7c33aec.mvb.07.exr
  oidn_capture_3f9677e7c33aec.07.json
```

Only bound AOVs are saved. Hardware depth (`hwDepth`) is saved as `hwz` instead of
`z`; non-inverted hardware depth is converted to the inverted (reverse-Z) hardware depth
of `hwz` (1 - depth, in FP32). Motion includes the depth delta as its third channel.
Textures cannot be captured: executing a filter whose images are textures raises
an `OIDN_ERROR_INVALID_OPERATION` error if capture is enabled.
History resets and filter rebuilds start a new sequence. At destruction, each sequence
still represented in the ring gets a separate directory. The ring retains N frames
in total across all sequences; frame indices do not restart after a reset.
JSON contains `exposure`, `jitterOffset`,
`motionScale`, `cameraNear`, `cameraFar`, and `cameraAspectRatio` (input width / height).
No projection matrix is written because the filter has no field-of-view input.
Unset exposure and an infinite far plane are `null`, while `cameraNear` and
`cameraFar` are omitted if they are not set. If the exposure is an image, the value
read from it is saved.
Other non-finite parameter values use the strings `NaN`, `Infinity`, and
`-Infinity` to keep JSON valid.

Captures always use the bundled TinyEXR library with lossless ZIP compression.
EXRs preserve the original channel count, FP16 or FP32 precision, and non-finite
pixel values. Four-channel color includes alpha in the same EXR file. No
OpenImageIO runtime dependency is needed for captures.

The training code discovers these EXRs directly, except for hardware depth, which it
does not support: `hwz` images must be converted to linear depth (`z`) first. Select
the matching trained result and `--upscale` value when running `infer.py`.
The training code applies `motionScale` when loading the images; the near/far values
are recorded for future replay support but not used.
Captures contain inputs, not the preceding recurrent state; a ring starting
mid-sequence needs history warmup during replay.

Capture stores original formats and strides in one reusable `Storage::Host` buffer,
which resides in system RAM. Overlapping AOV spans in the same buffer (or shared
pointer allocation) use one readback, including interleaved AOVs. Copies are queued
before filtering, including before any in-place output writes. EXR encoding, JSON formatting, and
disk writes are deferred until destruction. A wait once per full ring prevents overwriting pending
copies; destruction also waits. The entire ring is allocated before the first
readback. Memory use is approximately N times the largest retained frame's merged
input byte spans, including stride padding. Layout changes can grow or shrink the
whole ring, preserving retained frames and printing one allocation message with
the new total size. Shrinking waits until larger frames leave the ring. History
resets reuse the allocation. Builds with capture disabled contain no capture hooks;
runtime-disabled capture performs no readback or allocation.
