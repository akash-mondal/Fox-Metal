#!/bin/bash
# Precompiled shaders for the native renderer on Metal (--mgsv_native_api=metal): every game shader
# in a SPIR-V folder translated as the renderer would (mgsv_msl / mgsv_msl_ios, metal_shaders.cpp)
# and compiled to <key>.metallib, which the renderer loads instead of translating and compiling on
# the device (on an iPhone, minutes on a first launch, and a black screen meanwhile).
# Compiled with -fpreserve-invariance: the vertex shaders declare [[position, invariant]] so that a
# depth prepass and its depth-EQUAL pass compute the same z (the runtime compile sets
# preserveInvariance for the same reason).
# Needs Xcode's Metal toolchain. Output: metallib/ next to spirv_metal (iPhone: Documents).
#   tools/metal/make_metallibs.sh macos|ios <spirv dir> <out dir> [jobs]
set -euo pipefail
R="$(cd "$(dirname "$0")/../.." && pwd)"
PLATFORM=$1 SPIRV=$2 OUT=$3 JOBS=${4:-3}
BUILD=${MGSV_MAC_BUILD:-$R/gz/out/build/mac-arm64}
case $PLATFORM in
  macos) TOOL=$BUILD/mgsv_msl; TARGET=air64-apple-macos15.0; SDK=macosx ;;
  ios) TOOL=$BUILD/mgsv_msl_ios; TARGET=air64-apple-ios17.0; SDK=iphoneos ;;
  *) echo "platform: macos or ios"; exit 2 ;;
esac
nice -n 10 ninja -j 3 -C "$BUILD" "$(basename "$TOOL")" >/dev/null
mkdir -p "$OUT"
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
one() {
  spv=$1; n=$(basename "$spv" .spv)
  key=$("$TOOL" "$spv" main "$WORK/$n.metal") || { echo "translate fail $n"; return 0; }
  [ -s "$OUT/$key.metallib" ] && { rm -f "$WORK/$n.metal"; return 0; }
  xcrun -sdk $SDK metal -target $TARGET -std=metal3.0 -fpreserve-invariance -c "$WORK/$n.metal" -o "$WORK/$n.air" 2>"$WORK/$n.err" &&
    xcrun -sdk $SDK metallib "$WORK/$n.air" -o "$OUT/$key.metallib" 2>>"$WORK/$n.err" ||
    { echo "compile fail $n: $(head -c 300 "$WORK/$n.err")"; }
  rm -f "$WORK/$n.metal" "$WORK/$n.air" "$WORK/$n.err"
}
export -f one; export TOOL OUT WORK SDK TARGET
find "$SPIRV" -maxdepth 1 -name '*.spv' -print0 | xargs -0 -P "$JOBS" -n 1 nice -n 10 bash -c 'one "$1"' _
echo "metallib: $(ls "$OUT" | grep -c '\.metallib$') files in $OUT"
