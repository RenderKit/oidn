# Project Guidelines

Intel Open Image Denoise 3: a cross-vendor denoising library for CPUs and GPUs, built around
kernel-predicting U-Nets (KPU-Net). The project is WIP: only some of the planned filters are implemented
(see `doc/api_draft.md`), and only the SYCL backend, for Intel GPUs with XMX, works at the moment. This is
temporary, so do not design shared code around the current filters or Intel GPUs alone. Touch the other
backends only when asked.

Rules specific to SYCL or Intel GPUs are in the "SYCL only" sections or name SYCL; all others apply to every
backend.

Root-level build directories, dumps and logs are the owner's scratch. Disabled features are commented out,
never deleted; ask before removing anything.

## Working process
- Small steps: propose a staged plan, get approval, then one kernel at a time — validate, benchmark, check the assembly. Do exactly what was asked, nothing more or less; ask before renaming or removing beyond it. The owner edits files mid-task — never revert those. Confirm bug or spill claims (yours or a review agent's) on real hardware before changing code.
- Extend an existing op or kernel with a compile-time template parameter rather than adding a kernel or runtime branch; template over a count rather than duplicating variants; explicit named parameters over name prefixes. Fix at the cause — no compiler-quirk hacks, manual dependency patches, ad-hoc aliases or one-use helper types.
- Commits: short imperative subject that starts lowercase but is otherwise normally capitalized (`update AGENTS.md`); commits confined to one backend or major part of the project are prefixed with its name (`SYCL: improve performance`). Never stash or `git checkout <file>` to undo an edit — it discards unrelated work.

## Architecture principles
- Model-specific constants (channel layouts, feature indices) have one source of truth, included only by the model-aware ops; convolutions and other generic kernels stay model-agnostic.
- Every extra kernel template combination costs build time and binary size: unsupported combinations are pruned and throw at runtime rather than crash.
- Weights are embedded at build time and versioned separately: after switching branches verify they match the branch's model, and rebuild. Stale weights fail silently in tests and benchmarks; only the PyTorch comparison catches them.
- Never derive a primary parameter from a secondary one (filter size from channel count, data type from layout). Packing belongs to the data type, precision follows the weight type, layout names never encode bit width. A runtime-preferred feature order goes into the model/export, never into kernel remap constants.
- Temporal history lives in filter-owned tensors, never in the arena of temporaries, which later ops overwrite; every tensor an op reads must be declared as its graph input, or the arena recycles it silently.
- Kernels have no first-frame code path: history is zeroed on reset, so kernels never know the frame index. Per-frame parameters must never trigger a graph rebuild.

## Performance methodology
- Performance is a primary design priority: minimize overhead everywhere, especially in kernels and per-frame code, without compromising correctness or required validation. Keep data on the device; read back only when the API requires host data.
- Only the benchmark app's numbers count; never time the denoiser app. Noise is ~1% and the GPU drifts with temperature: snapshot each variant's libraries, run them interleaved for several rounds in one session, compare medians, keep an untouched filter as control, and warm up first.
- Scale the benchmark to the risk of the change: substantial kernel changes get full runs at all resolutions, small changes confirmed by the generated code a few rounds at fewer resolutions, codegen-identical changes none.
- Per-op microbenchmark timings are serialized and cold on the first run: use them only for A−B deltas and attribution.
- Refactors must be codegen-identical: hash every kernel's assembly (comments stripped) before and after; bit-identical output is not enough.
- A gain must clearly pay for its complexity: low-single-digit wins that add code get reverted. With equal performance keep the more compact variant; fewer instructions is a goal in itself.
- Think structurally (layouts, fusion, algorithm, model) as well as at instruction level; fix the code, never the compiler flags. Numerics-changing optimizations need explicit approval.
- Prefer folding a new per-pixel quantity into an existing tensor or into the op that already reads the data — bandwidth over modularity — but measure it.
- Dummy weights for shape experiments must replicate real channels; zeros or random values give unrealistic timings.

## Security and correctness
- Validate public API inputs and external data (images, parameters, weight blobs) at runtime: reject out-of-range values, invalid enums and unsupported combinations before any unsafe arithmetic, narrowing conversion or memory access. Keep the overhead minimal through compile-time guarantees and validation at boundaries; skip repeated checks only while their guarantee still holds.
- Internal invariants use side-effect-free assertions; runtime checks only where overhead and added complexity are negligible, and only for concrete risks or useful diagnostics. Input validation and failure handling never rely on assertions.
- Respect actual memory extents and alignment (base addresses, offsets, strides, padding); bounds-check rounded-up dispatches and support arbitrary positive image dimensions. Distinct handles or addresses do not prove disjoint storage — account for aliasing of shared, imported or in-place buffers.
- Keep ownership and synchronization explicit so resources stay valid until asynchronous work completes, including failure and cancellation paths; no leaks. After reallocation or reconfiguration (e.g. a resolution change) refresh every dependent address, binding and cached state before reuse.
- Reject unsupported options and report failures clearly; never silently substitute an implementation. Keep all builds warning-free: fix genuine issues, and use a narrowly scoped, justified suppression only when a fix is unwarranted.

## Training code is the reference
- The PyTorch code in `training/` defines the model and the filtering algorithm; the kernels of every backend are numerically matching ports. Model changes originate there — read the training diff and port exactly that.
- `training/` also holds the exporter, reference inference, datasets and reference outputs; each training result ships the exact code it was trained with. Exporting must be pure (two exports are identical) and dump instrumentation must not change numerics.
- Shared behaviour changes on both sides (training and runtime) in the same change, without making the runtime more expensive; never change training numerics on your own initiative. Quantization is applied identically and exactly once on both sides; reference anomalies are PyTorch bugs to fix there, never clamps to add in the kernels.
- Preprocessed datasets carry an integer version and are used only on an exact match: increase it with every change that breaks existing preprocessed datasets and would not be detected otherwise (e.g. stored values that change their meaning but not their shape).

## Validation
- Validate with `scripts/validate_temporal.sh` against the references of the exact result the embedded weights came from. Regenerate only the few reference frames you need; never overwrite a reference set.
- Quantized layers must match PyTorch bit-exactly; only the floating-point filter chain may differ by a couple of FP16 ULP. Know the model's quantization floor: temporal error starts at the no-history level and must converge monotonically — growing error is a recurrence bug.
- Compare images with `oiiotool --diff` "Mean error" (not RMS or the apps' max-error metric); test bit-exactness with `oiiotool --fail 0 --diff`, never by file hash — EXRs are never byte-identical. Parse numbers under `LC_ALL=C`.
- When debugging a divergence: max-abs first, end-to-end before per-layer, then cross-compare architectures and backends against each other and PyTorch. Confirm the build succeeded and the weights loaded before blaming a kernel.
- Also test resolutions that need padding, small and odd dimensions, resizing and resource reuse, failure paths, and, for recurrence changes, long sequences: border bugs are non-deterministic and surface late. Temporal output checks always cover every upscaling factor (1x, 2x and 3x). A pure layout change of a floating-point intermediate may differ at noise level on a few pixels; a weight-format change may not.
- Sequences must run in one process so the recurrence carries across frames.

## Code conventions
- Use 2 spaces per indentation level in all new files; never use tabs for indentation.
- Be pedantic about formatting, which is reviewed like code: align only groups of related consecutive lines (declarations, assignments, trailing comments), and keep such groups and continuation lines aligned after every edit, including scripted renames; keep lines within about 110 columns (never over 120); leave no stray padding behind. Recheck the formatting of every touched line before finishing a change.
- Naming follows the convolution kernels: `B*` for SIMD-level block sizes (input/output variants when they differ), `T*` for work-group tiles, trailing level index, `h/w` never `x/y`, loop iterators are the lowercase bound name, channel counts end in `C`, kernel sizes in `K`; template parameters and static constants are camelCase except pure abbreviations; `is` only on static copies of bool template parameters; no ALL_CAPS identifiers, no `num*` prefixes. Apply renames consistently, including abbreviations and derived terms; stale names are defects.
- A name says what it fuses: `ConvDesc` describes a convolution and nothing else, not even its activation; a descriptor or op that fuses several operations, including a convolution with its activation, says so in its name (`ConvBlock`).
- Pad to the layout block size by rounding up, not to the next power of two; derived sizes are named constexpr formulas, not magic numbers; struct members are set explicitly, never by positional braces. One quantity has one name across all ops; special cases are commented, not renamed. Reuse existing math helpers, constants and vector overloads.
- Comments: one terse line for simple things, detailed only for genuinely complex or algorithmic parts; describe what the code does now, never what it replaced, and never reference the Python code.
- Memory operations are named by what they do: load/store for contiguous elements, gather/scatter for per-lane addresses. Loads and gathers return their result; output parameters only when the result is merged into values passed in. Internal variants are overloads, not suffixed names; small vectors of channels are `vec<N, T>`, not ad-hoc types.
- Generic memory operations on tensors and images are methods of their accessors, named generically rather than after one use; the backend's common header holds only helpers that several kernels share. Helpers return their results rather than overwriting their inputs, unless the generated code suffers.
- Errors are thrown at commit time (never crash, never just warn); unknown parameter names are errors on every object type; a new filter parameter needs checks for the filters that lack it plus documentation. Redundant checks are deleted, not kept. After fixing a bug, audit for the same class. Remove scaffolding when the investigation ends.
- The documentation sources are in `doc/`: edit only those. `README.md` is generated from them for releases and may be out of date in between.

## Kernel principles
- **Iron rule for every kernel change:** validate correctness on every architecture you can reach, run the interleaved benchmark, and diff the assembly against the previous dump (instruction count, opcode histogram, zero spills). Spills are unacceptable; a suspicious instruction-count increase is a defect even when timing looks flat.
- Use the existing abstractions (e.g. the load/store helpers) and introduce new ones where they improve readability or compactness without hurting performance or meaningfully increasing the instruction count (verify with the assembly diff). Alignment handling belongs inside such helpers, driven by compile-time parameters, never runtime checks.
- Keep the architecture code paths of a backend unified: a per-arch difference is a constant or cap behind the arch compile-time switch, only for the architecture that needs it, and always measured on every architecture of the backend.
- Tensor accessor dimensions are padded: masks use the logical extent, and overshooting work-groups guard their columns.
- Numeric safety: anything narrowed to FP16 is clamped to the half range first (converting the float maximum yields infinity), unless it is a convex combination of values already in that range; inputs are sanitized at the read, which keeps everything filtered from them finite, the output and the history included, without further checks; filters use border-clamp padding, never zeros.
- Verify any resampler numerically against the PyTorch reference before trusting it.

## SYCL only: kernels for Intel GPUs
- ESIMD only: never scalar operations or scalar/scatter stores; block loads with a fast path plus an out-of-bounds slow path.
- Load/store helpers use block messages with a masked fallback; "block" in a name is only for real block messages. Small vectors of SIMD channels are `vec_simd<N, T, W>`.
- Loops indexing `simd` arrays must be fully unrolled — this is a correctness requirement, not an optimization.
- Register budgets differ per architecture (an Xe-HPG GRF is half an Xe2 GRF): spill-free on one is not spill-free on the other. Some architectures need an even thread count per group for DPAS.
- Xe2 is the primary architecture of the Xe2/Xe-HPC pair: name it first in comments and preprocessor conditions.
- IGC is very strict about how ESIMD kernels are invoked: change their support code (texture accessor, kernel entry, engine) only cosmetically, keep closures over accessors out of kernels, never work around a failure with inlining attributes, and always test the texture paths, which buffer-only runs miss.
- Xe2+ 2D block loads/stores must respect every documented surface restriction (64-byte aligned base, width at least 64 bytes and a multiple of 4, pitch a multiple of 16, 4-byte aligned X): the surface is the whole padded plane, and layouts and padding guarantee the rest. What one architecture tolerates in a test is not a guarantee.

## SYCL only: assembly dumps and spills on Intel GPUs
- Dump with `IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir> SYCL_CACHE_PERSISTENT=0 NEO_CACHE_PERSISTENT=0` on a run that exercises every kernel, alone (a concurrent invocation yields an empty directory), and verify one `.asm` per kernel appeared; files are named by the mangled kernel type (`c++filt`).
- The header gives `numGRF` (256 = large GRF) and the instruction count. A spill shows as a `//.spill size` header or more than one `scratch` reference; the lone scratch declaration is normal. Xe-HPG's `(spilled -> )` on flag-register declarations is not a memory spill.
- Trust the on-device JIT dump; AOT compilation disagrees about spills and is only for reading assembly of GPUs you lack.
- Fix spills by reducing live state (loop structure, fewer live accumulators, smaller block, unroll pragmas); source-level load ordering does not constrain the compiler. Large GRF is brute force: only when measured neutral on that architecture, never as a fix for a codegen regression, and selected at compile time, not by a runtime branch.

## Remote test machines
- Assume nothing is there: rsync the sources (excluding `.git`, build trees and datasets; one directory per command — multiple sources flatten) into a directory under `/tmp`, plus only the inputs you need, and build there; never rsync a build directory. `rsync -a` keeps mtimes, so touch the sources and prove the binary changed.
- Don't assume where `ssh` lands: use absolute `cd`. For SYCL, source the DPC++ environment in every remote command ("no supported devices" means it was not sourced). Run remote builds in the background; interrupting `ssh` does not kill the remote process.

## Tooling traps
- `pkill -f`/`pgrep -f` match your own shell; the working directory can persist between commands — use absolute paths.
- Count-asserting edit scripts leave half-applied trees; use count-agnostic replacements and check `git diff`. Bulk renames must also catch hand-unrolled uses.
