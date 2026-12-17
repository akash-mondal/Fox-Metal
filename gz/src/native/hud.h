// mgsv - performance HUD (--mgsv_native_hud): frame pacing, CPU, GPU, heat, battery, memory and
// streaming in one small panel, refreshed once a second (steady values and colors, no blinking).
// Drawn by the menu's Dear ImGui pass, so it costs a few hundred vertices a frame.

#pragma once

#include <cstdint>

struct ImDrawList;

namespace mgsv::native::hud {

// 0 off, 1 compact (one line), 2 full.
int Mode();

// Render thread, once per presented frame: the time since the last present, the render thread's
// recording time, and what the frame created (backend FrameStats).
void OnFrame(double interval_ms, double record_ms, uint32_t textures, uint32_t pipelines, uint32_t draws);
// GPU time of one frame (first to last command), whenever its fence retires.
void OnGpuFrame(double gpu_ms);
// Backend, every 60 frames: cache totals and budgets, and textures evicted so far.
void SetCaches(uint64_t texture_bytes, uint64_t texture_budget, uint64_t buffer_bytes, uint64_t buffer_budget,
               uint32_t textures_evicted);
// Fence copies (iPhone/Android without the draw guard): bytes copied over `frames` frames.
void SetFenceCopies(uint64_t bytes, uint32_t frames);

// Menu pass: draws the panel for a display of w x h pixels. `scale` is the menu's UI scale,
// `touch_overlay` whether the on-screen controls are showing (the panel moves clear of them).
void Draw(ImDrawList* list, float w, float h, float scale, bool touch_overlay);

}  // namespace mgsv::native::hud
