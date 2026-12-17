// mgsv - MetalFX on the native renderer's Metal backend (--mgsv_native_api=metal; metalfx.mm).
//
// Encoded into the plume command list's own MTLCommandBuffer (RenderCommandList::
// beginExternalEncoding) with the SDK's current MetalFX scalers.
#pragma once

#include <cstdint>

#include <plume_render_interface.h>

namespace mgsv::native::metalfx {

// The GPU samples BC (DXT) compressed textures (Macs; iPhones whose GPU reports it).
bool SupportsBC();

// src's top-left src_width x src_height upscaled into the whole of dst (a render target with
// UNORDERED_ACCESS) by MetalFX's spatial scaler. False: MetalFX cannot (the caller stretches).
// hdr_scene: the 3D scene before post-processing (linear HDR; a scaler of its own).
bool SpatialUpscale(plume::RenderCommandList* list, plume::RenderTexture* src, uint32_t src_width,
                    uint32_t src_height, plume::RenderTexture* dst, bool hdr_scene = false);

// Temporal anti-aliasing (and upscaling when output is larger than color_width x color_height):
// the jittered scene colour, its depth (Depth32Float), camera motion in pixels (RG16Float, this
// frame's position to the previous frame's) and the jitter of this frame's draws, in pixels.
struct TemporalInputs {
  plume::RenderTexture* color = nullptr;
  uint32_t color_width = 0, color_height = 0;
  plume::RenderTexture* depth = nullptr;
  plume::RenderTexture* motion = nullptr;
  plume::RenderTexture* output = nullptr;  // RENDER_TARGET | UNORDERED_ACCESS
  float jitter_x = 0, jitter_y = 0;
  bool reset = false;           // a camera cut: no history
  bool depth_reversed = false;  // 1 is near
  bool auto_exposure = true;
};
bool TemporalScale(plume::RenderCommandList* list, const TemporalInputs& in);

// Frame generation (MetalFX frame interpolation, macOS/iOS 26): the frame between the previous
// and this one's HUD-less colour, with this frame's HUD (ui: the finished frame, colour and HUD
// composited) laid over it. Depth and motion as TemporalInputs, at input_width x input_height.
struct InterpolateInputs {
  plume::RenderTexture* color = nullptr;  // this frame without the HUD
  plume::RenderTexture* prev_color = nullptr;
  plume::RenderTexture* ui = nullptr;  // this frame as shown
  plume::RenderTexture* depth = nullptr;
  plume::RenderTexture* motion = nullptr;
  plume::RenderTexture* output = nullptr;  // RENDER_TARGET | UNORDERED_ACCESS
  uint32_t input_width = 0, input_height = 0;
  float jitter_x = 0, jitter_y = 0;
  float delta_time = 1.0f / 30.0f;
  float near_plane = 0.1f, far_plane = 10000.0f, fov_degrees = 60.0f, aspect = 16.0f / 9.0f;
  bool reset = false;
  bool depth_reversed = false;
  bool share_scaler = true;  // the frame's MetalFX temporal scaler made the color: chained with it
};
bool Interpolate(plume::RenderCommandList* list, const InterpolateInputs& in);

}  // namespace mgsv::native::metalfx
