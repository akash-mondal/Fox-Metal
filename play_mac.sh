#!/bin/zsh
# play_mac.sh GAME_DIR [args...]: play on the Mac with the native Metal renderer.
# GAME_DIR is the folder you extracted from your own Ground Zeroes disc (default.xex and the rest).
# Extra arguments override the defaults, e.g. --mgsv_fps_limit=30 or --ui.fullscreen=false.
D="$(cd "$(dirname "$0")" && pwd)"
GAME=${1:?usage: play_mac.sh GAME_DIR [args...]}; shift
L=$D/rexglue-sdk/out/install/mac-rel/lib; B=$D/gz/out/build/mac-arm64
for l in librexgpu-xenos.dylib libMoltenVK.dylib; do ln -sf $L/$l $B/$l; done
exec env DYLD_LIBRARY_PATH=$L $B/mgsv_gz --game_data_root="$GAME" --gpu_plugin=xenos \
  --mgsv_native=on --mgsv_native_api=metal --gpu_skip_rendering=true --gpu_skip_rendering_keep_memexport=true \
  --vulkan_skip_rendering_small_shared_memory=false --readback_memexport_fast=false \
  --mgsv_native_fence_wait=false "$@"
