#!/usr/bin/env bash

## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

# Temporal correctness validation: runs oidnDenoise over an image sequence with the
# RTViewportTemporalDenoiseUpscale filter and compares every output frame against the reference
# frames written by training/infer.py.
#
# The whole sequence is denoised by a single oidnDenoise run, which reuses one filter, so the temporal
# recurrence carries across the frames. Denoising the frames in separate runs would reset the history
# for every frame and prove nothing.
#
# The metric is the "Mean error" of oiiotool (mean absolute difference). Do not use the --maxerror
# option of oidnDenoise, which is thresholded, or the "RMS error" of oiiotool, which overweights
# fireflies. The first frame is usually the worst because it has no history yet.
#
# Usage: scripts/validate_temporal.sh <input prefix> <reference prefix>
#
# The frames are <prefix>.<AOV>.<4-digit frame>.exr, and the parameters of the input frames are
# <input prefix>.<4-digit frame>.json. The references must be from the training result of the embedded
# weights, rendered with the same upscaling factor, e.g.:
#   training/infer.py -D data -d test -r <result> --upscale 2 -O infer --device cpu --compile off
#   scripts/validate_temporal.sh data/test/<sequence> infer/test/<sequence>.<result>
#
# The settings below can be overridden with environment variables. Requires oiiotool in the PATH. On
# Windows, run the script in Git Bash.

set -e
export LC_ALL=C # the output of oiiotool is parsed below, which needs '.' as the decimal separator

if [ $# -ne 2 ]; then
  echo "Usage: $0 <input prefix> <reference prefix>" >&2
  exit 2
fi

INPUT="$1"
REF="$2"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

DEVICE="${DEVICE:-sycl}"
UPSCALE="${UPSCALE:-2}"         # output resolution = input resolution * UPSCALE
START_FRAME="${START_FRAME:-0}"
NUM_FRAMES="${NUM_FRAMES:-32}"
MAX_MEAN="${MAX_MEAN:-3.0e-3}"  # maximum mean error of a frame
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
OUT_DIR="${OUT_DIR:-/tmp/oidn_validate_temporal}"
KEEP_OUTPUT="${KEEP_OUTPUT:-1}" # 0 = delete the denoised frames when done

DENOISE="$BUILD_DIR/oidnDenoise"

GREEN='\033[92m'; RED='\033[91m'; YELLOW='\033[93m'; RESET='\033[0m'

# Check the prerequisites
[ -x "$DENOISE" ] || { echo "ERROR: oidnDenoise not found at $DENOISE (build it first)" >&2; exit 2; }
command -v oiiotool >/dev/null || { echo "ERROR: oiiotool is not in the PATH" >&2; exit 2; }

# The color input can have the legacy extension too
FIRST=$(printf "%04d" "$START_FRAME")
COLOR=col
[ -f "$INPUT.$COLOR.$FIRST.exr" ] || COLOR=hdr
[ -f "$INPUT.$COLOR.$FIRST.exr" ] || { echo "ERROR: input frame not found: $INPUT.col.$FIRST.exr" >&2; exit 2; }

for i in $(seq "$START_FRAME" $((START_FRAME + NUM_FRAMES - 1))); do
  f=$(printf "%04d" "$i")
  [ -f "$REF.col.$f.exr" ] || { echo "ERROR: reference frame not found: $REF.col.$f.exr" >&2; exit 2; }
done

# The weights are embedded in the library, so an old build would silently validate the old model
for tza in "$ROOT"/weights/*.tza; do
  cpp="$BUILD_DIR/weights/$(basename "$tza" .tza).cpp"
  if [ -f "$cpp" ] && [ "$tza" -nt "$cpp" ]; then
    echo -e "${YELLOW}WARNING${RESET}: $tza is newer than the embedded weights, rebuild first"
  fi
done

mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR"/out.*.exr
LOG="$OUT_DIR/oidnDenoise.log"

echo "Input:     $INPUT"
echo "Reference: $REF"
echo "Output:    $OUT_DIR"
echo "Device: $DEVICE, upscale: ${UPSCALE}x, frames: $START_FRAME..$((START_FRAME + NUM_FRAMES - 1))"
echo

# Denoise the sequence
echo "Running oidnDenoise ..."
if ! "$DENOISE" -d "$DEVICE" -f RTViewportTemporalDenoiseUpscale -u "$UPSCALE" \
     --col  "$INPUT.$COLOR.%04d.exr" --dalb "$INPUT.dalb.%04d.exr" \
     --salb "$INPUT.salb.%04d.exr"   --nrm  "$INPUT.nrm.%04d.exr"  \
     --rgh  "$INPUT.rgh.%04d.exr"    --z    "$INPUT.z.%04d.exr"    \
     --mvb  "$INPUT.mvb.%04d.exr"    -j     "$INPUT.%04d.json"     \
     -sf "$START_FRAME" -nf "$NUM_FRAMES" -o "$OUT_DIR/out.%04d.exr" >"$LOG" 2>&1; then
  echo -e "${RED}ERROR${RESET}: oidnDenoise failed:" >&2
  tail -20 "$LOG" >&2
  exit 2
fi

# Compare the frames
echo "Comparing the frames ..."
echo
sum=0; worst=""; worst_frame=""; failed=0; first=""; last=""

for i in $(seq "$START_FRAME" $((START_FRAME + NUM_FRAMES - 1))); do
  f=$(printf "%04d" "$i")
  out="$OUT_DIR/out.$f.exr"

  if [ ! -f "$out" ]; then
    echo -e "  frame $f  ${RED}MISSING OUTPUT${RESET}"
    failed=$((failed + 1)); continue
  fi

  # oiiotool returns an error if the images differ, which is expected here, and prints the mean error
  # only in that case
  diff=$(oiiotool "$REF.col.$f.exr" "$out" --diff 2>/dev/null | tr -d '\r' || true)
  mean=$(echo "$diff" | sed -n 's/.*Mean error = \([^ ]*\).*/\1/p' | head -n 1)
  if [ -z "$mean" ] && echo "$diff" | grep -q "^PASS"; then mean=0; fi

  if [ -z "$mean" ]; then
    echo -e "  frame $f  ${RED}COMPARE FAILED${RESET} (size mismatch or unreadable)"
    failed=$((failed + 1)); continue
  fi

  # Written so that NaN fails too
  if awk -v m="$mean" -v t="$MAX_MEAN" 'BEGIN {exit !(m ~ /^[0-9]/ && m+0 <= t+0)}'; then
    printf "  frame %s  mean=%s  %b\n" "$f" "$mean" "${GREEN}OK${RESET}"
  else
    printf "  frame %s  mean=%s  %b\n" "$f" "$mean" "${RED}FAIL${RESET} (> $MAX_MEAN)"
    failed=$((failed + 1))
  fi

  sum=$(awk -v a="$sum" -v b="$mean" 'BEGIN {printf "%.10g", a+b}')
  if [ -z "$worst" ] || awk -v m="$mean" -v w="$worst" 'BEGIN {exit !(m+0 > w+0)}'; then
    worst="$mean"; worst_frame="$f"
  fi
  [ -z "$first" ] && first="$mean"
  last="$mean"
done

# Print the summary
echo
printf "  average mean : %s\n" "$(awk -v s="$sum" -v n="$NUM_FRAMES" 'BEGIN {printf "%.4e", s/n}')"
printf "  worst frame  : %s (frame %s)\n" "$worst" "$worst_frame"
printf "  first -> last: %s -> %s\n" "$first" "$last"
# The recurrence must converge: the last frame should not be worse than the first one without history
if awk -v a="$first" -v b="$last" 'BEGIN {exit !(b+0 > a+0)}'; then
  echo -e "  ${YELLOW}WARNING${RESET}: the error grew over the sequence, check the temporal recurrence"
fi
echo

[ "$KEEP_OUTPUT" = "0" ] && rm -f "$OUT_DIR"/out.*.exr

if [ "$failed" -eq 0 ]; then
  echo -e "${GREEN}PASS${RESET}  all $NUM_FRAMES frame(s) within $MAX_MEAN"
  exit 0
else
  echo -e "${RED}FAIL${RESET}  $failed of $NUM_FRAMES frame(s) exceeded $MAX_MEAN or could not be compared"
  exit 1
fi
