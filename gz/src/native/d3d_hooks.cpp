// mgsv - every XDK D3D hook used by the native renderer (shadow mode: observe, then call
// through). Addresses and argument layouts: d3d_map.h / docs/d3d_map.md.

#include "capture.h"
#include "d3d_map.h"
#include "renderer.h"
#include "stats.h"

#include <rex/cvar.h>
#include <rex/hook.h>
#include <rex/kernel.h>
#include <rex/system.h>

#include <atomic>
#include <mutex>
#include <chrono>
#include <rex/logging.h>
#include <fmt/format.h>
#include <string>
#include <cstring>

namespace mgsv {
void PaceSwap();
}
namespace mgsv::native {
void ProbeFrame() {}  // MGSV: no D3D call-count probe list yet
}

using namespace mgsv::native;

REXCVAR_DECLARE(std::string, mgsv_native);

namespace {
std::atomic<uint64_t> g_unhandled[4];
void NoteUnhandledDraw(int kind) {
  uint64_t n = g_unhandled[kind].fetch_add(1, std::memory_order_relaxed);
  if ((n & (n + 1)) == 0)  // 1, 2, 4, 8, ...
    REXLOG_WARN("[native] unhandled draw entry {} called {} times", kind, n + 1);
}
}  // namespace

#ifndef MGSV_HOOK_MASK
#define MGSV_HOOK_MASK 0xFFFFFFFFull
#endif
#if !MGSV_NO_D3D_HOOKS
#define MGSV_COUNT_HOOK(addr, counter) \
  REX_EXTERN(__imp__sub_##addr);       \
  REX_HOOK_RAW(sub_##addr) {           \
    StatCount(counter);                \
    __imp__sub_##addr(ctx, base);      \
  }

#if (MGSV_HOOK_MASK >> 20) & 1
MGSV_COUNT_HOOK(82E430C8, kStatRs)
#endif

// MGSV: occlusion queries are not hooked yet (D3DQuery_Issue was not matched in the image); the
// command processor answers them.

// Fox's other draw entry points (all from its D3D command interpreter sub_832F4CA0 / 832F2F50 /
// 832F3088 / 832F3410): tessellated draws (VGT_OUTPUT_PATH_CNTL = 1) and two unnamed ones. Counted
// only, until a frame shows them in use.
#if (MGSV_HOOK_MASK >> 0) & 1
REX_EXTERN(__imp__sub_82E2C2C8);
REX_HOOK_RAW(sub_82E2C2C8) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32; NoteUnhandledDraw(0); __imp__sub_82E2C2C8(ctx, base); }
#endif

#if (MGSV_HOOK_MASK >> 1) & 1
REX_EXTERN(__imp__sub_82E2C768);
REX_HOOK_RAW(sub_82E2C768) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32; NoteUnhandledDraw(1); __imp__sub_82E2C768(ctx, base); }
#endif

#if (MGSV_HOOK_MASK >> 2) & 1
REX_EXTERN(__imp__sub_82E340F0);
REX_HOOK_RAW(sub_82E340F0) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32; NoteUnhandledDraw(2); __imp__sub_82E340F0(ctx, base); }
#endif

#if (MGSV_HOOK_MASK >> 3) & 1
REX_EXTERN(__imp__sub_82E34990);
REX_HOOK_RAW(sub_82E34990) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32; NoteUnhandledDraw(3); __imp__sub_82E34990(ctx, base); }
#endif


// DrawIndexedVertices(dev, ...) / DrawVertices(dev, ...)
#if (MGSV_HOOK_MASK >> 4) & 1
REX_EXTERN(__imp__sub_82E2BE50);
REX_HOOK_RAW(sub_82E2BE50) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  StatCount(kStatDrawIndexed);
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); OnDrawIndexed(base, ctx.r3.u32, ctx.r4.u32, ctx.r5.u32, ctx.r6.u32, ctx.r7.u32); }
  uint32_t device = ctx.r3.u32;
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); ProbeDrawBefore(device); }
  __imp__sub_82E2BE50(ctx, base);
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); ProbeDrawAfter(device); }
}
#endif


#if (MGSV_HOOK_MASK >> 5) & 1
REX_EXTERN(__imp__sub_82E2BA38);
REX_HOOK_RAW(sub_82E2BA38) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  StatCount(kStatDraw);
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); OnDraw(base, ctx.r3.u32, ctx.r4.u32, ctx.r5.u32, ctx.r6.u32); }
  __imp__sub_82E2BA38(ctx, base);
}
#endif


// 82E22700(dev, ...): runs recorded D3D command buffers (writes PM4 INDIRECT_BUFFER packets, the
// only game-called D3D function that does). The draws inside them were captured while recording.
#if (MGSV_HOOK_MASK >> 6) & 1
REX_EXTERN(__imp__sub_82E22700);
REX_HOOK_RAW(sub_82E22700) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  uint32_t device = ctx.r3.u32;
  auto write = [&] { return __builtin_bswap32(*reinterpret_cast<const uint32_t*>(base + device + d3d::kDevCmdWrite)); };
  uint32_t before = device ? write() : 0;
  __imp__sub_82E22700(ctx, base);
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); if (device) OnCommandBufferRun(device, before, write()); }
}
#endif

// SetPixelShader(dev, shader) / SetVertexShader(dev, shader) / SetIndices(dev, ib).
// (Skate 3's labels for the first two were swapped; the bound containers' type flags decide.)
#if (MGSV_HOOK_MASK >> 7) & 1
REX_EXTERN(__imp__sub_82E26CB8);
REX_HOOK_RAW(sub_82E26CB8) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  StatCount(kStatPs);
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); OnSetPixelShader(ctx.r3.u32, ctx.r4.u32); }
  __imp__sub_82E26CB8(ctx, base);
}
#endif


#if (MGSV_HOOK_MASK >> 8) & 1
REX_EXTERN(__imp__sub_82E26EC0);
REX_HOOK_RAW(sub_82E26EC0) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  StatCount(kStatVs);
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); OnSetVertexShader(ctx.r3.u32, ctx.r4.u32); }
  __imp__sub_82E26EC0(ctx, base);
}
#endif


#if (MGSV_HOOK_MASK >> 9) & 1
REX_EXTERN(__imp__sub_82E25228);
REX_HOOK_RAW(sub_82E25228) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  StatCount(kStatIndices);
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); OnSetIndices(ctx.r3.u32, ctx.r4.u32); }
  __imp__sub_82E25228(ctx, base);
}
#endif


// BeginVertices(dev, primitive, vertex count, stride) -> r3 = vertex write pointer;
// EndVertices(dev) after the CPU wrote them.
#if (MGSV_HOOK_MASK >> 10) & 1
REX_EXTERN(__imp__sub_82E2B578);
REX_HOOK_RAW(sub_82E2B578) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  StatCount(kStatBeginVerts);
  uint32_t device = ctx.r3.u32, primitive = ctx.r4.u32, count = ctx.r5.u32, stride = ctx.r6.u32;
  __imp__sub_82E2B578(ctx, base);
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); OnBeginVertices(device, primitive, count, stride, ctx.r3.u32); }
}
#endif


#if (MGSV_HOOK_MASK >> 11) & 1
REX_EXTERN(__imp__sub_82E2B568);
REX_HOOK_RAW(sub_82E2B568) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); OnEndVertices(); }
  __imp__sub_82E2B568(ctx, base);
}
#endif


// Inline ALU constant load (dev, bank 0 VS / 1 PS, start, count) -> r3 = data pointer.
#if (MGSV_HOOK_MASK >> 12) & 1
REX_EXTERN(__imp__sub_83319698);
REX_HOOK_RAW(sub_83319698) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  uint32_t bank = ctx.r4.u32, start = ctx.r5.u32, count = ctx.r6.u32;
  __imp__sub_83319698(ctx, base);
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); OnInlineConstants(bank, start, count, ctx.r3.u32); }
}
#endif



// SetPending_AluConstants(dev, dirty mask (64-bit, MSB = registers 0-3), base 0x4000/0x4400, shadow):
// flushes shadow registers to the GPU, replacing inline-loaded values for those registers.
#if (MGSV_HOOK_MASK >> 13) & 1
REX_EXTERN(__imp__sub_82E43460);
REX_HOOK_RAW(sub_82E43460) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  StatCount(kStatAlu);
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); OnFlushConstants(ctx.r5.u32 == 0x4400 ? 1 : 0, ctx.r4.u64); }
  __imp__sub_82E43460(ctx, base);
}
#endif


// SetVertexShaderConstantF / SetPixelShaderConstantF (dev, start, data, count): shadow writes.
#if (MGSV_HOOK_MASK >> 14) & 1
REX_EXTERN(__imp__sub_82E269C0);
REX_HOOK_RAW(sub_82E269C0) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); OnSetConstants(0, ctx.r4.u32, ctx.r6.u32); }
  __imp__sub_82E269C0(ctx, base);
}
#endif


#if (MGSV_HOOK_MASK >> 15) & 1
REX_EXTERN(__imp__sub_82E26A98);
REX_HOOK_RAW(sub_82E26A98) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); OnSetConstants(1, ctx.r4.u32, ctx.r6.u32); }
  __imp__sub_82E26A98(ctx, base);
}
#endif


// SetStreamSource(dev, stream, vb, offset, stride)
#if (MGSV_HOOK_MASK >> 16) & 1
REX_EXTERN(__imp__sub_82E25108);
REX_HOOK_RAW(sub_82E25108) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  StatCount(kStatStreams);
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); OnSetStreamSource(ctx.r3.u32, ctx.r4.u32, ctx.r5.u32, ctx.r6.u32, ctx.r7.u32); }
  __imp__sub_82E25108(ctx, base);
}
#endif


// D3DDevice_Clear(dev, count, rects, flags, color, z (f1), stencil)
#if (MGSV_HOOK_MASK >> 17) & 1
REX_EXTERN(__imp__sub_82E2B4A8);
REX_HOOK_RAW(sub_82E2B4A8) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  // The register shadow is read after the call: Clear first applies pending render-target state
  // (surface pitch/bases). Read before, a clear of the 640-pitch shadow cascades at EDRAM 000 hit
  // the 1280-pitch scene depth there, and the far-plane fog meshes then covered the whole screen.
  uint32_t device = ctx.r3.u32, count = ctx.r4.u32, rects = ctx.r5.u32, flags = ctx.r6.u32, color = ctx.r7.u32,
           stencil = ctx.r9.u32;
  float z = float(ctx.f1.f64);  // Z takes r8's slot
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); OnClearBegin(device); }
  __imp__sub_82E2B4A8(ctx, base);
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SelectPacket(hook_device); OnClear(device, flags, color, z, stencil, rects ? count : 0, rects); }
}
#endif


// D3DDevice_Resolve(dev, flags, src rect, dest texture, dest point, level, slice, clear color (r10),
// clear Z (f1), clear stencil, parameters)
#if (MGSV_HOOK_MASK >> 18) & 1
REX_EXTERN(__imp__sub_82E42388);
REX_HOOK_RAW(sub_82E42388) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  std::unique_lock<std::recursive_mutex> capture_lock(CaptureMutex());
  SelectPacket(hook_device);
  OnResolve(ctx.r3.u32, ctx.r4.u32, ctx.r5.u32, ctx.r6.u32, ctx.r7.u32, ctx.r10.u32, float(ctx.f1.f64), ctx.r8.u32,
            ctx.r9.u32);
  capture_lock.unlock();
  __imp__sub_82E42388(ctx, base);
}
#endif


// 82E2F6B0(device, segment descriptors, count, ...): launches command segments into the ring.
REX_EXTERN(__imp__sub_82E2F6B0);
REX_HOOK_RAW(sub_82E2F6B0) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  uint32_t descriptors = ctx.r4.u32, count = ctx.r5.u32;
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); OnSegmentsRun(hook_device, descriptors, count); }
  __imp__sub_82E2F6B0(ctx, base);
}

// 82E2ED20(device, packets, dwords): writes prepared PM4 into Direct3D's predicated-tiling buffer;
// 82E3D8C0 (tiling end) passes it the INDIRECT_BUFFER packets that launch Fox's worker command
// blocks. The packets are scanned before they are written.
REX_EXTERN(__imp__sub_82E2ED20);
REX_HOOK_RAW(sub_82E2ED20) {
  const uint32_t device = ctx.r3.u32, packets = ctx.r4.u32, dwords = ctx.r5.u32;
  if (packets && dwords && dwords <= 1024) {
    std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex());
    OnWorkerBlocksLaunched(device, packets, packets + dwords * 4);  // (guest virtual)
  }
  __imp__sub_82E2ED20(ctx, base);
}

// 82E44008(device, shader, base): the shader's embedded constant table {u16 float4 index, u16 dwords,
// u32 offset from base} becomes LOAD_ALU_CONSTANT packets inside the draw call.
REX_EXTERN(__imp__sub_82E44008);
REX_HOOK_RAW(sub_82E44008) {
  const uint32_t shader = ctx.r4.u32, data_base = ctx.r5.u32;
  if (shader) {
    auto rd32 = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<const uint32_t*>(base + a)); };
    auto rd16 = [&](uint32_t a) { return uint16_t(base[a] << 8 | base[a + 1]); };
    if (uint32_t off = rd32(shader + 20)) {
      const uint32_t table = shader + off;
      uint32_t at = table + 20;
      const uint32_t end = at + rd32(table + 16);
      std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex());
      for (int guard = 0; at < end && guard < 256; guard++) {
        const uint32_t index = rd16(at), dwords = rd16(at + 2);
        if (!dwords) break;
        const uint32_t source = rd32(at + 4) + data_base;
        OnConstantLoad(index * 4, dwords, source);
        at += 8;
      }
    }
  }
  __imp__sub_82E44008(ctx, base);
}

// D3DDevice_Swap(dev, ...)
#if (MGSV_HOOK_MASK >> 19) & 1
REX_EXTERN(__imp__sub_82E28A30);
REX_HOOK_RAW(sub_82E28A30) {
  [[maybe_unused]] const uint32_t hook_device = ctx.r3.u32;
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SetMainDevice(hook_device); ProbeFrame(); }
  using sclock = std::chrono::steady_clock;
  static sclock::time_point last_end = sclock::now();
  static double sum_game = 0, sum_capture = 0, sum_pace = 0, sum_swap = 0, max_capture = 0, max_swap = 0, max_game = 0;
  static uint32_t n = 0;
  const auto t0 = sclock::now();
  { std::lock_guard<std::recursive_mutex> capture_lock(CaptureMutex()); SetMainDevice(hook_device); OnCaptureSwap(hook_device, ctx.r4.u32); }
  const auto t1 = sclock::now();
  mgsv::PaceSwap();  // --mgsv_fps_limit (outside the capture lock)
  const auto t2 = sclock::now();
  if (!StatsEnabled()) {
    __imp__sub_82E28A30(ctx, base);
    const auto t3 = sclock::now();
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const double game = ms(last_end, t0), cap = ms(t0, t1), pace = ms(t1, t2), sw = ms(t2, t3);
    sum_game += game, sum_capture += cap, sum_pace += pace, sum_swap += sw;
    max_game = std::max(max_game, game), max_capture = std::max(max_capture, cap), max_swap = std::max(max_swap, sw);
    last_end = t3;
    if (++n == 300) {  // MGSV: where a frame's time goes on the game thread
      REXLOG_INFO("[frame-time] avg/max ms: game {:.1f}/{:.1f} capture+submit {:.1f}/{:.1f} pacing {:.1f} D3D swap {:.1f}/{:.1f}",
                  sum_game / n, max_game, sum_capture / n, max_capture, sum_pace / n, sum_swap / n, max_swap);
      sum_game = sum_capture = sum_pace = sum_swap = max_capture = max_swap = max_game = 0, n = 0;
    }
    return;
  }
  uint32_t device = ctx.r3.u32;
  auto begin = std::chrono::steady_clock::now();
  __imp__sub_82E28A30(ctx, base);
  StatsSwap(begin, std::chrono::steady_clock::now(), device);
}
#endif


#endif  // MGSV_NO_D3D_HOOKS

// (MGSV memcpy probe on 82DFF6D0 removed: it hooked every guest memcpy)
