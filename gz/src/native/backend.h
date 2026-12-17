// mgsv - native renderer backend: replays a recorded guest frame through Plume.
//
// Render-thread only. Owns the bindless descriptor heaps, the pipeline layout the XenosRecomp
// shaders expect (texture heaps in sets 0-2, samplers in set 3, three buffer addresses as push
// constants), and the caches keyed by guest state: shaders, pipelines, render targets (by EDRAM
// base/format/pitch), resolve targets (by guest address), textures, samplers and vertex/index
// buffers.

#pragma once

#include <plume_render_interface.h>

#include <cstdint>
#include <vector>
#include <memory>
#include <string>

struct ImDrawData;

namespace mgsv::native {

struct FramePacket;
class DeferredCommandList;

// Tree-orb diagnostic (backend.cpp DiagFor): F11 cycles the mode, logs/diag_mode sets it.
void CycleDiagMode();
void SetDiagMode(uint32_t mode);

class Backend {
 public:
  Backend();
  ~Backend();
  bool Init(plume::RenderDevice* device);
  // <name> (e.g. "ps_<HASH>.spv") was in the SPIR-V folder read at start-up (no disk access).
  static bool SpirvListed(const std::string& name);

  // Records the frame into `list`. Returns the texture holding the guest front buffer (in
  // SHADER_READ layout) and its descriptor index, or nullptr when the frame has none yet.
  // `stream`: `list` again when it is a DeferredCommandList whose replay thread may also finish
  // the draws (--mgsv_native_record_workers); the backend decides per frame whether it does.
  plume::RenderTexture* Execute(const FramePacket& frame, plume::RenderCommandList* list,
                                uint32_t* front_descriptor, DeferredCommandList* stream = nullptr);

  // Frames in flight: the renderer records frame N+1 while the GPU runs frame N. Everything a
  // frame leaves for after its fence (uploads, deferred frees, resolve writebacks) is kept per
  // slot: BeginFrame(slot) before Execute, EndFrame(slot) once the command list is recorded, and
  // FrameComplete(slot) after that slot's fence passed (and before its next BeginFrame).
  static constexpr uint32_t kFramesInFlight = 2;
  void BeginFrame(uint32_t slot);
  void EndFrame(uint32_t slot);
  void FrameComplete(uint32_t slot);

  // A frame dump is being recorded (the renderer waits for that frame synchronously).
  bool Dumping() const;
  // Dump the next executed frame (F9 in the native window), like --mgsv_native_dump_frame.
  void RequestDump();

  // Counters of the last executed frame, for the hitch log.
  struct FrameStats {
    uint32_t draws, skipped, pipelines_created, textures;
    uint32_t rewritten;  // draws whose guest data changed since the D3D call, drawn without a copy
    double shader_ms, pipeline_ms, texture_ms, resolve_ms;  // time in cache misses / resolves
  };
  FrameStats LastStats() const;
  // Pipelines still to compile while the picture waits for them (the last complete frame is being
  // repeated, or the start-up warm-up of the last runs' pipelines is going); 0: nothing to show.
  uint32_t Preparing() const;
  // Pipelines the warm-up compiled since the last call (for the pipeline cache save).
  uint32_t TakeWarmCompiled();
  // Times the next `frames` frames pass by pass (as --mgsv_native_pass_gpu_times does) and logs the
  // table once; the renderer calls it when the GPU frame becomes very slow (--mgsv_native_slow_gpu_ms).
  void SamplePassTimes(uint32_t frames);

  // One line per draw of the last executed frame, for the glitch inspector (--mgsv_native_flicker_catch).
  struct DrawNote {
    uint64_t vs, ps;
    uint32_t rt0, depth, vb, vb_size, stride, ib, start, count, prim;
    int32_t base_vertex;
    uint32_t tex[4];  // base addresses of the first four bound textures
    uint8_t copied, rewritten, skipped, uploads;  // data from a copy / changed since the D3D call / texture uploads
    float vsc[48];  // vertex shader constants c0-c11 (only those the shader reads are captured)
    uint64_t data;  // DrawDataHash of its vertex and index data as recorded (one-frame changes)
    uint32_t edram;  // colour 0 EDRAM base | format << 12 | pitch << 16
    uint64_t ps_hash_consts = 0;  // hash of the pixel shader constant registers it reads
    std::string ps_consts;        // the sun pass only (vs E43FC991): those registers, "cN=x,y,z,w"
  };
  const std::vector<DrawNote>& LastNotes() const;
  // The last frame's recording breakdown when it took over 10 ms (empty otherwise).
  const std::string& SlowReport() const;

  // Frame dump (--mgsv_native_dump_frame=N): every resolve of guest frame N is captured right
  // after it executes; WriteDump saves them as PNGs once the frame's fence passed.
  void WriteDump();

  // Draws `descriptor` (a 2D texture in the heap) over the bound framebuffer.
  // mode, scale: the present options of native_blit.hlsl's PSMain (1: Xbox 360 TV look, 2: Auto HDR
  // up to scale). hudless: with Auto HDR, keep the HUD at SDR white (the frame's HUD-less copy).
  static constexpr uint32_t kPresentTvLook = 1, kPresentHdr = 2, kPresentGsr = 4;
  void Blit(plume::RenderCommandList* list, uint32_t descriptor, plume::RenderFormat target_format, uint32_t mode = 0,
            float scale = 1.0f, bool hudless = false);
  // Auto HDR: take the frame's HUD-less copy (as frame generation does) also without frame generation.
  void SetHudlessForHdr(bool on);
  // This frame drew the 3D world (its camera was found): not a logo, video or loading screen.
  bool SceneThisFrame() const;
  // Widescreen: this frame drew a 16:9-only full-screen layer (a sniper scope's mask, a Scaleform
  // movie's full-stage backdrop: the phone's web pages, save prompts), which leaves the sides of a
  // wider screen showing the world: the presenter covers them with black bars.
  bool Overlay169ThisFrame() const;

  // Ambient bars: shrinks `descriptor` into a tiny target of the backend's (binding its framebuffer:
  // the caller binds its own again) and returns that target's descriptor, 0 when unavailable;
  // AmbientFill then stretches it, blurred and darkened, over the bound framebuffer (w x h).
  uint32_t AmbientShrink(plume::RenderCommandList* list, uint32_t descriptor);
  // Metal: the front buffer upscaled to width x height by MetalFX's spatial scaler, as a texture
  // descriptor to present in its place; 0 when not available (Vulkan, an older device).
  uint32_t MetalFxUpscale(plume::RenderCommandList* list, plume::RenderTexture* front, uint32_t width, uint32_t height);
  // Metal: MetalFX frame generation (--mgsv_native_metalfx_framegen), recorded into list after the
  // frame's own lists: the frame between the previous one and this one (front, as shown), its HUD
  // over it. Its descriptor (*texture: the texture), or 0: none this frame.
  uint32_t FrameGen(plume::RenderCommandList* list, plume::RenderTexture* front, float delta_time,
                    plume::RenderTexture** texture);

  // The last frame's camera: position and forward direction (world space), false when no scene
  // draw showed it (menus, loading).
  bool CameraPose(float position[3], float forward[3]);
  // The last frame's camera, render sizes and MetalFX state, as text (captures: info.txt).
  std::string CaptureReport();
  void AmbientFill(plume::RenderCommandList* list, uint32_t descriptor, uint32_t w, uint32_t h, float brightness,
                   plume::RenderFormat target_format);

  // Draws `value` as an on-screen counter with its top-left corner at (x, y).
  void DrawCounter(plume::RenderCommandList* list, uint32_t value, int32_t x, int32_t y, uint32_t scale,
                   plume::RenderFormat target_format);

  // The settings menu's ImGui draw lists over the bound framebuffer (menu.cpp).
  void DrawMenu(plume::RenderCommandList* list, const ImDrawData* data, plume::RenderFormat target_format);

  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace mgsv::native
