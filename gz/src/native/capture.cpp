#include <unordered_set>
// mgsv - guest D3D state tracking and frame recording for the native renderer.
//
// Hooks report bound objects (index buffer, streams, shaders) and commands here; each draw
// snapshots the device register shadow and constants into the current FramePacket, which the
// Swap hook hands to the render thread. --mgsv_native_layout_probe=N logs the objects seen by
// the first draws of guest frame N (used to verify layouts before the draw path relies on them).

#include "capture.h"
#include "hud.h"

#include "d3d_map.h"
#include "frame.h"
#include "hud.h"
#include "paths.h"
#include "renderer.h"
#include "shaders.h"
#include "xenos_regs.h"

#include <unordered_map>
#include <vector>
#include <algorithm>
#include <rex/cvar.h>
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#include <rex/kernel.h>
#include <rex/logging.h>
#include <rex/system.h>

#define XXH_FORCE_MEMORY_ACCESS 0  // memcpy reads: the default breaks type aliasing (see backend.cpp)
#define XXH_INLINE_ALL
#include <xxhash.h>

#include "safe_read.h"
#include "../gpu_fence_wait.h"
#include "draw_guard.h"
#include <unistd.h>
#include <TargetConditionals.h>
#include <mach/mach.h>
#include <pthread.h>
#include <malloc/malloc.h>
#include <objc/message.h>
#include <objc/runtime.h>
#if TARGET_OS_IPHONE
#include <dlfcn.h>
#include <execinfo.h>
#include <os/proc.h>
#endif
extern "C" void* MTLCreateSystemDefaultDevice(void);
#if TARGET_OS_IPHONE
extern "C" int mgsv_ios_thermal_state();  // ios_setup.mm
extern "C" int mgsv_ios_battery(int* charging);  // percent (-1: not known yet); ios_setup.mm
extern "C" void mgsv_ios_watch_system(void (*cb)(int kind, int value));  // ios_setup.mm
#endif
// Bytes the process has allocated on the (only) Metal device: MoltenVK's buffers and textures.
static uint64_t MetalAllocatedBytes() {
  static void* device = MTLCreateSystemDefaultDevice();
  if (!device) return 0;
  using Fn = uint64_t (*)(void*, SEL);
  return reinterpret_cast<Fn>(objc_msgSend)(device, sel_registerName("currentAllocatedSize"));
}

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <array>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>
#include <string>


REXCVAR_DECLARE(std::string, mgsv_native);
REXCVAR_DEFINE_BOOL(mgsv_native_sample_memo, true, "MGSV",
                    "Native renderer: a buffer's change fingerprint taken once a frame (reused while no write "
                    "reached it)");
// Off: measured 12-06 in the tank scene, 4.28 against 4.32 ms a frame on the game's render thread
// (no gain: the per-page loops are not what that thread spends its time on).
REXCVAR_DEFINE_BOOL(mgsv_native_use_memo, false, "MGSV",
                    "Draw capture: a repeat draw of a buffer in the same frame skips the draw guard's per-page "
                    "bookkeeping while no write notification ran since (live)");
REXCVAR_DEFINE_BOOL(mgsv_native_sample_memo_early, true, "MGSV",
                    "Draw capture: reuse a buffer's fingerprint within a frame before its pages are "
                    "write-protected (with --mgsv_native_draw_guard_defer they are at the frame's swap; live)");
REXCVAR_DEFINE_BOOL(mgsv_native_sample_memo_frames, true, "MGSV",
                    "Draw capture: with the draw guard, a buffer's sample is kept across frames (16 at most) "
                    "while no write reached its pages");
REXCVAR_DEFINE_BOOL(mgsv_native_sample_memo_unguarded, true, "MGSV",
                    "Native renderer: the per-frame buffer fingerprint memo without draw_guard too (iPhone): "
                    "within one frame");
REXCVAR_DEFINE_BOOL(mgsv_native_snapshot_draws, false, "MGSV",
                    "Copy every draw's vertex and index data at the D3D call instead of reading guest "
                    "memory when the frame is recorded");
REXCVAR_DEFINE_INT32(mgsv_native_fence_lag, 0, "MGSV",
                     "Kicks the game's GPU fence is held back (the real GPU runs behind the CPU; released "
                     "when the command processor idles and at every swap)");
// On by default on macOS: the renderer there runs up to a few frames behind (record ~20-33 ms per
// open-world frame), so the game recycled streamed meshes and textures under queued frames:
// one-frame exploded geometry, black ground and sky (ow2: ~5 per 1000 frames, 2 in 21000 with the
// wait, same fps). Android's renderer runs behind the same way (record ~25 ms a frame). Linux
// keeps the copies.
// Not on the iPhone (12-03): its slower recording kept the command processor at the fences ~30 ms a
// frame, and opening the pause menu then crashed in the game's Scaleform code (a half-built menu
// object, 12-02 and 12-03) or spun forever. The draw guard keeps the fenced draws' data there.
#if defined(__APPLE__) && TARGET_OS_IPHONE
#define MGSV_FENCE_WAIT_DEFAULT false
#else
#define MGSV_FENCE_WAIT_DEFAULT true
#endif
REXCVAR_DEFINE_BOOL(mgsv_native_fence_wait, MGSV_FENCE_WAIT_DEFAULT, "MGSV",
                    "The command processor waits at a GPU fence until the renderer recorded the draws before "
                    "it (textures too) when their frame is complete, instead of copying their vertex data");
// Short timeouts let the game recycle buffers during slow iOS recording or MoltenVK slot waits.
#define MGSV_FENCE_WAIT_MS_DEFAULT 1000
REXCVAR_DEFINE_INT32(mgsv_native_fence_wait_ms, MGSV_FENCE_WAIT_MS_DEFAULT, "MGSV",
                     "Longest wait of the command processor at a GPU fence for the renderer (then it copies, "
                     "or gives up for the frame being recorded; Mac: stalls past 100 ms left one-frame slabs)");
// The copies are made for the frame the game is still building, when it waits on a fence before
// its Swap; with a slow renderer that came in bursts of 160-310 MB of vertex data per 300 frames,
// and the iPhone 13 mini's CPU memory jumped by 250-420 MB within a second at those bursts
// (11-27: memory warnings at 464 MB left, and one run ended there with no report). Past this
// many MB held in copies, a draw is not copied: the renderer reads its guest memory as Linux
// always does (a one-frame wrong mesh at worst, against the app being closed).
// iPhone: half of the memory iOS still gives the app (os_proc_available_memory), at least 96 MB.
// A fixed 96 MB (iPhone 13 mini) left 1,099 draws uncopied in an iPhone 17's startup burst, each a
// one-frame stretched mesh, with 1.7 GB still free; the jetsam limit is what must not be reached.
#if defined(__APPLE__) && TARGET_OS_IPHONE
#define MGSV_FENCE_COPY_BUDGET_MB -1
#else
#define MGSV_FENCE_COPY_BUDGET_MB 0
#endif
REXCVAR_DEFINE_INT32(mgsv_native_fence_copy_budget_mb, MGSV_FENCE_COPY_BUDGET_MB, "MGSV",
                     "Most MB of memory held for fence copies at once; past it draws are not copied (0: no limit, "
                     "-1: half the memory iOS still gives the app, at least 96)");
REXCVAR_DEFINE_BOOL(mgsv_native_fence_wait_draw, false, "MGSV",
                    "Experiment, with --mgsv_native_fence_wait: wait only until the draw before the fence is "
                    "recorded, not its whole frame (the command processor then reaches the fences of the frame "
                    "still being built and copies ~3x more draw data: no gain measured, Mac swapping)");
REXCVAR_DEFINE_BOOL(mgsv_native_fence_copy, true, "MGSV",
                    "Keep a draw's vertex and index data when the GPU fence after it is reached before the "
                    "frame was recorded (the game may reuse that memory from then on): through the draw guard "
                    "when it is on, else copied");
REXCVAR_DEFINE_BOOL(mgsv_native_fence_copy_with_guard, false, "MGSV",
                    "Copy fenced draws' data even with the draw guard on (as before 12-03; A/B comparisons)");
REXCVAR_DEFINE_BOOL(mgsv_native_check_draw_data, false, "MGSV",
                    "Hash every draw's vertex and index data at capture and again at record time, and log how "
                    "many draws the game rewrote in between (diagnostic; costs ~40% of both threads)");
REXCVAR_DEFINE_BOOL(mgsv_native_dump_on_collapse, false, "MGSV",
                    "Diagnostic: dump the first frame with a collapsed tree leaf draw (tree orbs)");
REXCVAR_DEFINE_BOOL(mgsv_native_pm4_scan, false, "MGSV",
                    "Diagnostic: log ALU constant writes found in the PM4 stream between draws (tree orbs)");
REXCVAR_DEFINE_INT32(mgsv_native_layout_probe, 0, "MGSV",
                     "Log objects and register shadow for the first draws of this guest frame");


namespace mgsv::native {
namespace {

constexpr int kProbeDraws = 6;
constexpr uint32_t kStreamCount = kMaxStreams;

struct BoundState {
  uint32_t index_buffer = 0, vertex_shader = 0, pixel_shader = 0;
  uint32_t streams[kStreamCount][3] = {};  // vertex buffer object, offset, stride
};
// MGSV: Fox Engine records D3D command buffers on several threads at once (each with its own
// device), so the bound state and the pending inline loads are per thread; the frame packet they
// append to is shared, under CaptureMutex() (taken by every hook in d3d_hooks.cpp).
thread_local BoundState g_bound;

// ALU constants the game writes inline into the command buffer (83319698 returns where the data
// goes), which never reach the device shadow. Kept per register until a regular
// Set*ShaderConstantF overwrites the register again.
struct InlineConstants {
  uint8_t data[2][256][16];
  bool valid[2][256];
  bool any = false;
  // The pending load: its data is written by the caller after 83319698 returns.
  uint32_t pending_ptr = 0, pending_bank = 0, pending_start = 0, pending_count = 0;
};
thread_local InlineConstants g_inline_consts;

void FlushInlineConstants() {
  auto& c = g_inline_consts;
  if (!c.pending_ptr) return;
  const uint8_t* src = REX_KERNEL_MEMORY()->TranslateVirtual(c.pending_ptr);
  for (uint32_t i = 0; i < c.pending_count && c.pending_start + i < 256; i++) {
    std::memcpy(c.data[c.pending_bank][c.pending_start + i], src + 16 * i, 16);
    c.valid[c.pending_bank][c.pending_start + i] = true;
  }
  c.any = true;
  c.pending_ptr = 0;
}
// MGSV: the main device's commands go to the frame packet as captured; commands Fox's worker
// threads record into their own devices wait in g_worker_packet until Direct3D launches the
// segment holding them (OnSegmentsRun), which is where they execute.
FramePacket g_main_packet, g_worker_packet;
FramePacket* g_cur = &g_main_packet;
// The draw this thread captured last (shader-embedded constant loads patch it, OnConstantLoad).
thread_local int64_t g_last_draw = -1;
thread_local FramePacket* g_last_draw_packet = nullptr;
uint32_t g_main_device = 0;
uint64_t g_consts_from_main = 0;  // worker constants taken from the main device (log)
uint64_t g_worker_frames = 0;  // frames the oldest pending worker command has waited
#define g_packet (*g_cur)
std::atomic<uint32_t> g_ring_base{0}, g_ring_size{0};
uint32_t g_frame_ring_start = 0, g_serial = 0;
uint32_t g_capture_device = 0;  // the device the current hook captures for (SelectPacket)
bool InRing(uint32_t phys) {
  const uint32_t b = g_ring_base.load(std::memory_order_relaxed), n = g_ring_size.load(std::memory_order_relaxed);
  return n && phys >= b && phys - b < n;
}
uint32_t RingDist(uint32_t phys) {
  const uint32_t b = g_ring_base.load(std::memory_order_relaxed), n = g_ring_size.load(std::memory_order_relaxed);
  if (!n) return 0;
  return ((phys - b) + n - (g_frame_ring_start - b)) % n;
}
// A command just captured: worker commands (written straight into the ring) know their position.
void NoteCaptured(Command& c) {
  c.serial = g_serial++;
  c.worker = g_capture_device && g_main_device && g_capture_device != g_main_device;
  if (InRing(c.pm4)) c.ring_pos = c.pm4;
}
}  // namespace
}  // namespace mgsv::native
extern "C" __attribute__((visibility("default"))) void rex_ring_buffer_initialized(uint32_t base, uint32_t size) {
  mgsv::native::g_ring_size = 0;
  mgsv::native::g_ring_base = base;
  mgsv::native::g_ring_size = size;
  REXLOG_INFO("[native] primary ring {:08X}, {} KB", base, size >> 10);
}
namespace mgsv::native {
void SelectPacket(uint32_t device) {
  g_cur = &g_main_packet;  // (one packet; OrderByExecution sorts it into GPU order)
  g_capture_device = device;
}
void SetMainDevice(uint32_t device) {
  g_main_device = device;
  g_cur = &g_main_packet;
}
std::recursive_mutex& CaptureMutex() {
  static std::recursive_mutex m;
  return m;
}
namespace {
std::atomic<uint64_t> g_frame{0};
struct Collapse {
  bool frame_bad = false, frame_good = false, requested = false;
  uint32_t streak = 0;  // consecutive frames with only collapsed leaf draws
} g_collapse;
int g_probe_logged = 0;

uint32_t be32(const uint8_t* p) { return uint32_t(p[0]) << 24 | p[1] << 16 | p[2] << 8 | p[3]; }
uint16_t be16(const uint8_t* p) { return uint16_t(p[0] << 8 | p[1]); }

const uint8_t* Guest(uint32_t addr) { return REX_KERNEL_MEMORY()->TranslateVirtual(addr); }

std::string Words(const uint8_t* p, int n) {
  std::string s;
  for (int i = 0; i < n; i++) s += fmt::format("{:08X} ", be32(p + 4 * i));
  return s;
}

bool Probing() {
  int32_t at = REXCVAR_GET(mgsv_native_layout_probe);
  return at > 0 && g_frame.load(std::memory_order_relaxed) == uint64_t(at) && g_probe_logged < kProbeDraws;
}

void ProbeDraw(const char* kind, uint32_t device) {
  g_probe_logged++;
  const uint8_t* dev = Guest(device);
  REXLOG_INFO("[native-probe] {} ib={:08X} vs={:08X}/{:016X} ps={:08X}/{:016X}", kind, g_bound.index_buffer,
              g_bound.vertex_shader, ShaderHash(g_bound.vertex_shader), g_bound.pixel_shader,
              ShaderHash(g_bound.pixel_shader));
  for (int i = 0; i < 4; i++)
    if (uint32_t rt = be32(dev + d3d::kDevRenderTargets + 4 * i))
      REXLOG_INFO("[native-probe]   rt{} {:08X}: {}", i, rt, Words(Guest(rt), 12));
  if (uint32_t ds = be32(dev + d3d::kDevDepthStencil))
    REXLOG_INFO("[native-probe]   ds {:08X}: {}", ds, Words(Guest(ds), 12));
  REXLOG_INFO("[native-probe]   viewport: {}", Words(dev + d3d::kDevViewport, 6));
}

// Guest D3D resources: a 24-byte header (Common, RefCount, Fence, ReadFence, Identifier,
// BaseFlush), then the type-specific part.
constexpr uint32_t kResourceHeader = 24;

}  // namespace

void OnSetIndices(uint32_t, uint32_t index_buffer) { g_bound.index_buffer = index_buffer; }

void OnSetStreamSource(uint32_t, uint32_t stream, uint32_t vb, uint32_t offset, uint32_t stride) {
  if (stream < kStreamCount) {
    g_bound.streams[stream][0] = vb;
    g_bound.streams[stream][1] = offset;
    g_bound.streams[stream][2] = stride;
  }
}

void OnInlineConstants(uint32_t bank, uint32_t start, uint32_t count, uint32_t data) {
  FlushInlineConstants();
  if (bank > 1 || !data) return;
  auto& c = g_inline_consts;
  c.pending_ptr = data;
  c.pending_bank = bank;
  c.pending_start = start;
  c.pending_count = count;
}

void OnSetConstants(uint32_t bank, uint32_t start, uint32_t count) {
  FlushInlineConstants();
  auto& c = g_inline_consts;
  if (!c.any || bank > 1) return;
  for (uint32_t i = start; i < start + count && i < 256; i++) c.valid[bank][i] = false;
}

void OnFlushConstants(uint32_t bank, uint64_t dirty_mask) {
  FlushInlineConstants();
  auto& c = g_inline_consts;
  if (!c.any || bank > 1) return;
  for (uint32_t group = 0; group < 64; group++)
    if (dirty_mask & (1ull << (63 - group)))
      for (uint32_t r = 4 * group; r < 4 * group + 4; r++) c.valid[bank][r] = false;
}

void OnSetVertexShader(uint32_t, uint32_t shader) { g_bound.vertex_shader = shader; }
void OnSetPixelShader(uint32_t, uint32_t shader) { g_bound.pixel_shader = shader; }

// Resource headers store the CPU virtual address; the 0xE0000000 range maps to physical memory
// with a 0x1000 offset, so masking off the top bits would point one page early.
static void FlushIndexedVertices();

static uint32_t GuestPhysical(uint32_t virtual_address) {
  uint32_t physical = REX_KERNEL_MEMORY()->GetPhysicalAddress(virtual_address);
  return physical != UINT32_MAX ? physical : virtual_address & 0x1FFFFFFF;
}

// Where the device writes its next PM4 packet: the ring, or a D3D command buffer being recorded.
static uint32_t WritePointer(uint32_t device) {
  uint32_t write = be32(Guest(device) + d3d::kDevCmdWrite);
  return write ? GuestPhysical(write) : 0;
}

// Diagnostic (tree orbs): parses the PM4 the device wrote since the previous draw and counts ALU
// constant writes by packet kind, following INDIRECT_BUFFERs one level. another title's wind-animated tree
// leaves (VS AF15EF63) read _globalEntityScale from c232; in some frames the D3D shadow holds a
// stale value there for all of them, so the per-tree value must reach the GPU some other way.
namespace pm4scan {
constexpr uint64_t kLeafVs = 0xAF15EF63BB4B093Full;
constexpr uint32_t kWatchReg = 0x4000 + 232 * 4;  // VS c232.x
uint32_t g_pos = 0;
uint32_t g_watch[4] = {};
const char* g_watch_src = "none";
uint32_t g_watch_addr = 0;
struct Stats {
  uint32_t draws = 0, set_alu = 0, load_alu = 0, type0_alu = 0, set2 = 0, set_shader = 0, ibs = 0, resets = 0;
  uint32_t watch_set = 0, watch_load = 0, watch_type0 = 0, watch_other = 0;
  uint32_t checked = 0, vs_mismatch = 0, ps_mismatch = 0;
} g_stats;
// Shader identity check: the microcode the GPU loads (IM_LOAD / IM_LOAD_IMMEDIATE, hashed like the
// emulator keys it) against the shaders the capture used. A draw's own IM_LOADs and draw packet are
// written after the capture hook, so the first draw packet of the next scan belongs to it.
uint64_t g_loaded[2] = {};  // vertex, pixel microcode hash

// Guest physical memory read through process_vm_readv: unallocated guest pages may be protected,
// and a fault here (on the game's D3D thread) hangs the game. False if any of it is unreadable.
bool SafeCopy(uint32_t phys, uint32_t size, std::vector<uint8_t>& out) {
  out.resize(size);
  if (!size) return true;
  if (phys >= 0x20000000 || size > 0x20000000 - phys) return false;
  return SafeReadMemory(out.data(), REX_KERNEL_MEMORY()->TranslatePhysical(phys), size);
}
struct Expected {
  bool valid = false;
  uint64_t ucode[2] = {}, container[2] = {};
} g_expected;

void CheckDraw() {
  if (!g_expected.valid) return;
  g_expected.valid = false;
  g_stats.checked++;
  static uint32_t logged = 0;
  for (int t = 0; t < 2; t++) {
    if (!g_expected.ucode[t] || !g_loaded[t] || g_expected.ucode[t] == g_loaded[t]) continue;
    (t ? g_stats.ps_mismatch : g_stats.vs_mismatch)++;
    if (logged < 80) {
      logged++;
      REXLOG_INFO("[native-pm4] {} mismatch: captured {:016X} (ucode {:016X}), GPU loads ucode {:016X} = {:016X}",
                  t ? "ps" : "vs", g_expected.container[t], g_expected.ucode[t], g_loaded[t],
                  ContainerForUcode(g_loaded[t]));
    }
  }
}

void Note(uint32_t reg, uint32_t n, const uint8_t* data, const char* src, uint32_t addr, uint32_t& counter) {
  if (reg + n <= kWatchReg || reg > kWatchReg + 3) return;
  counter++;
  for (uint32_t i = 0; i < 4; i++)
    if (kWatchReg + i >= reg && kWatchReg + i < reg + n) g_watch[i] = data ? be32(data + 4 * (kWatchReg + i - reg)) : 0;
  g_watch_src = src;
  g_watch_addr = addr;
}

void Parse(uint32_t begin, uint32_t end, int depth) {
  std::vector<uint8_t> segment, extra;
  if (!SafeCopy(begin, end - begin, segment)) {
    g_stats.resets++;
    return;
  }
  const uint8_t* p = segment.data();
  uint32_t size = end - begin;
  for (uint32_t at = 0; at + 4 <= size;) {
    uint32_t h = be32(p + at);
    uint32_t type = h >> 30;
    if (type == 2) {
      at += 4;
      continue;
    }
    if (type == 1) {
      at += 12;
      continue;
    }
    uint32_t count = ((h >> 16) & 0x3FFF) + 1;
    const uint8_t* body = p + at + 4;
    if (at + 4 + 4 * count > size) break;
    if (type == 0) {
      uint32_t reg = h & 0x7FFF;
      if (reg >= 0x4000 && reg < 0x4800) {
        g_stats.type0_alu++;
        Note(reg, (h & 0x8000) ? 1 : count, body, "type0", 0, g_stats.watch_type0);
      }
    } else {
      uint32_t op = (h >> 8) & 0x7F;
      if (op == 0x2D && count >= 1) {  // SET_CONSTANT
        uint32_t ot = be32(body);
        if (((ot >> 16) & 0xFF) == 0) {
          g_stats.set_alu++;
          Note(0x4000 + (ot & 0x7FF), count - 1, body + 4, "SET_CONSTANT", 0, g_stats.watch_set);
        }
      } else if (op == 0x2F && count >= 3) {  // LOAD_ALU_CONSTANT
        uint32_t addr = be32(body) & 0x1FFFFFFC, ot = be32(body + 4), n = be32(body + 8) & 0xFFF;
        if (((ot >> 16) & 0xFF) == 0 && SafeCopy(addr, 4 * n, extra)) {
          g_stats.load_alu++;
          Note(0x4000 + (ot & 0x7FF), n, extra.data(), "LOAD_ALU_CONSTANT", addr, g_stats.watch_load);
        }
      } else if (op == 0x55 || op == 0x56) {  // SET_CONSTANT2 / SET_SHADER_CONSTANTS (register index)
        (op == 0x55 ? g_stats.set2 : g_stats.set_shader)++;
        Note(be32(body) & 0xFFFF, count - 1, body + 4, op == 0x55 ? "SET_CONSTANT2" : "SET_SHADER_CONSTANTS", 0,
             g_stats.watch_other);
      } else if (op == 0x27 && count >= 2) {  // IM_LOAD: type | address, start << 16 | dwords
        uint32_t at_type = be32(body), dwords = be32(body + 4) & 0xFFFF, addr = at_type & 0x1FFFFFFC;
        if ((at_type & 3) < 2 && dwords && SafeCopy(addr, dwords * 4, extra))
          g_loaded[at_type & 3] = XXH3_64bits(extra.data(), dwords * 4);
      } else if (op == 0x2B && count >= 2) {  // IM_LOAD_IMMEDIATE: type, start << 16 | dwords, code
        uint32_t t = be32(body), dwords = be32(body + 4) & 0xFFFF;
        if (t < 2 && dwords && dwords <= count - 2) g_loaded[t] = XXH3_64bits(body + 8, dwords * 4);
      } else if (op == 0x22 || op == 0x36) {  // DRAW_INDX / DRAW_INDX_2
        CheckDraw();
      } else if (op == 0x3F && count == 2 && depth == 0) {  // INDIRECT_BUFFER
        g_stats.ibs++;
        uint32_t ib = be32(body) & 0x1FFFFFFC, dwords = be32(body + 4) & 0xFFFFF;
        if (dwords && dwords < 0x10000) Parse(ib, ib + dwords * 4, 1);
      }
    }
    at += 4 + 4 * count;
  }
}

void OnDraw(uint32_t write, uint64_t vs_hash, const uint8_t* captured_vs) {
  if (write > g_pos && write - g_pos < (1u << 20) && g_pos && write <= 0x20000000) Parse(g_pos, write, 0);
  else g_stats.resets++, g_expected.valid = false;
  g_pos = write;
  g_stats.draws++;
  g_expected.valid = true;
  g_expected.container[0] = ShaderHash(g_bound.vertex_shader);
  g_expected.container[1] = ShaderHash(g_bound.pixel_shader);
  g_expected.ucode[0] = ShaderUcodeHash(g_bound.vertex_shader);
  g_expected.ucode[1] = ShaderUcodeHash(g_bound.pixel_shader);
  static uint32_t logged = 0;
  if (vs_hash == kLeafVs && logged < 60) {
    logged++;
    uint32_t c[4];
    for (int i = 0; i < 4; i++) c[i] = be32(captured_vs + 232 * 16 + 4 * i);
    auto f = [](uint32_t v) { float x; std::memcpy(&x, &v, 4); return x; };
    REXLOG_INFO("[native-pm4] leaf draw: captured c232 ({:.3f},{:.3f},{:.3f},{:.3f}), last ring write "
                "({:.3f},{:.3f},{:.3f},{:.3f}) by {} {:08X}",
                f(c[0]), f(c[1]), f(c[2]), f(c[3]), f(g_watch[0]), f(g_watch[1]), f(g_watch[2]), f(g_watch[3]),
                g_watch_src, g_watch_addr);
  }
  if (g_stats.draws % 50000 == 0) {
    auto& s = g_stats;
    REXLOG_INFO("[native-pm4] per 50000 draws: ALU writes SET_CONSTANT {} LOAD_ALU_CONSTANT {} type0 {} "
                "SET_CONSTANT2 {} SET_SHADER_CONSTANTS {}, indirect buffers {}, scan resets {}; c232 written by "
                "SET_CONSTANT {} LOAD {} type0 {} other {}; shader check {} draws, vs mismatches {}, ps {}",
                s.set_alu, s.load_alu, s.type0_alu, s.set2, s.set_shader, s.ibs, s.resets, s.watch_set,
                s.watch_load, s.watch_type0, s.watch_other, s.checked, s.vs_mismatch, s.ps_mismatch);
    s = {};
  }
}
}  // namespace pm4scan

// Copies the index slice and the vertex range a draw reaches into the same arena.
static std::atomic<uint32_t> g_snapshot_alloc_failures{0};  // fence copies dropped: no memory for the arena
template <class Translate>
static void SnapshotDrawDataFrom(DrawCommand& d, ByteArena& arena, Translate translate) {
  const size_t before = arena.size();
  bool failed = false;  // the arena could not grow: no copy (as over the budget)
  auto push = [&](const uint8_t* data, uint32_t size) {
    uint32_t offset = uint32_t(arena.size());
    if (uint8_t* p = failed ? nullptr : arena.TryGrow(size)) std::memcpy(p, data, size);
    else failed = true;
    return offset;
  };
  uint32_t first = d.start, last = d.start + d.count;  // vertices [first, last)
  if (d.indexed) {
    uint32_t isz = d.index32 ? 4 : 2;
    // MGSV: materialize just the requested slice of a paged snapshot.
    const uint8_t* ip = d.index_address && d.count && (uint64_t(d.start) + d.count) * isz <= d.index_size
                            ? translate(d.index_address, d.index_size, d.start * isz, d.count * isz) : nullptr;
    first = ~0u, last = 0;
    if (ip) {
      d.snap_index = push(ip, d.count * isz);
      if (failed) {
        d.snap_index_size = 0;
        return;
      }
      d.snap_index_size = d.count * isz;
      // Streaming can change guest memory between the copy and the scan. Use the indices
      // that the renderer will actually replay to find the matching vertex range.
      ip = arena.data() + d.snap_index;
      for (uint32_t i = 0; i < d.count; i++) {
        uint32_t v = isz == 4 ? be32(ip + 4 * i) : uint32_t(ip[2 * i] << 8 | ip[2 * i + 1]);
        if (isz == 4 || v != 0xFFFF) first = std::min(first, v), last = std::max(last, v + 1);
      }
      if (first < last) first += uint32_t(d.base_vertex), last += uint32_t(d.base_vertex);
    }
  }
  if (first < last && last - first <= (1u << 20)) {
    d.snap_first = first;
    d.snap_vertices = last - first;
    for (uint32_t s = 0; s < kMaxStreams; s++) {
      const auto& sb = d.streams[s];
      if (!sb.address || !sb.stride || sb.size <= sb.offset) continue;
      uint64_t lo = uint64_t(first) * sb.stride, hi = std::min<uint64_t>(uint64_t(last) * sb.stride, sb.size - sb.offset);
      if (lo >= hi) { d.snap_vertices = 0; break; }
      // MGSV: keep full-stream validation but read only the used vertices.
      const uint8_t* src = translate(sb.address + sb.offset, sb.size - sb.offset, uint32_t(lo), uint32_t(hi - lo));
      if (!src) { d.snap_vertices = 0; break; }
      d.snap_stream[s] = push(src, uint32_t(hi - lo));
      d.snap_stream_bytes[s] = uint32_t(hi - lo);
      d.snap_vertices = std::min<uint32_t>(d.snap_vertices, uint32_t((hi - lo) / sb.stride));
    }
  }
  if (failed) {
    d.snap_vertices = 0;
    g_snapshot_alloc_failures++;
  }
  if (!d.snap_vertices) {
    d.snap_index_size = 0;
    arena.Shrink(arena.size() - before);
  }
}

static void SnapshotDrawData(DrawCommand& d, ByteArena& arena) {
  auto* mem = REX_KERNEL_MEMORY();
  // MGSV: ordinary guest snapshots still read directly from the mapping.
  SnapshotDrawDataFrom(d, arena, [mem](uint32_t address, uint32_t, uint32_t offset, uint32_t) {
    return mem->TranslatePhysical(address) + offset;
  });
}

// --mgsv_native_fence_copy: the renderer records a frame after its Swap, but the command processor
// writes the GPU fences that follow each draw as it goes (mid-frame), and from then on the game
// may reuse the draw's memory (streaming recycles it constantly while driving): a draw read after
// that rendered from new data for one frame (huge stray meshes over the sky). Every draw is
// queued with the fence that follows it; when the command processor reaches that fence before
// the frame is recorded, the draw's data is copied then; during the recording it waits instead.
// A copy at the D3D call itself is too early: some buffers are still being filled then.
struct PendingCopy {
  uint64_t frame;
  uint32_t draw, fence;
  bool indexed, index32, is_inline;
  int32_t base_vertex;
  uint32_t start, count, index_address, index_size;
  StreamBinding streams[kMaxStreams];
};
struct FenceCopy {
  DrawCommand d;  // snap_* offsets into the frame's g_fence_arenas entry
};
// One arena per frame for its fence copies, handed to the packet whole (ApplyFenceCopies swaps it
// in): the copies were vectors of their own, moved into the packet's arena again on the render
// thread (3-5 MB a frame in the open world: ~13% of that thread). Spares keep their capacity.
static std::map<uint64_t, ByteArena> g_fence_arenas;
static std::vector<ByteArena> g_spare_fence_arenas;
static std::mutex g_copy_mutex;
static std::condition_variable g_copy_cv;
static std::deque<PendingCopy> g_pending_copies;
// Draws are queued here by the game's render thread under a lock of their own: g_copy_mutex is
// held by the command processor through its copies and waits (the game's D3D thread spent ~16% of
// its time blocked on it). Moved into g_pending_copies (DrainIncomingCopies) under g_copy_mutex.
static std::mutex g_incoming_mutex;
static std::vector<PendingCopy> g_incoming_copies, g_incoming_spare;
static void DrainIncomingCopies() {  // g_copy_mutex held
  {
    std::lock_guard lock(g_incoming_mutex);
    if (g_incoming_copies.empty()) return;
    std::swap(g_incoming_copies, g_incoming_spare);
  }
  for (const auto& p : g_incoming_spare) g_pending_copies.push_back(p);
  g_incoming_spare.clear();
}
static std::map<std::pair<uint64_t, uint32_t>, FenceCopy> g_fence_copies;  // (frame, draw)
static uint64_t g_copy_floor = 0;           // frames below this were recorded
static uint64_t g_recording = ~0ull;        // frame being recorded
// Of g_recording: draws that read their data. Written by the renderer's record thread after
// every draw, so it has a cache line of its own: it sat next to g_fence_address, which the game's
// render thread wrote at every draw, and the two threads took the line from each other 3,000
// times a frame (DrawsRecorded alone was 2.7% of the record thread on the S23 FE).
struct alignas(64) RecordedDraws {
  std::atomic<uint32_t> count{0};
};
static RecordedDraws g_recorded;
static std::atomic<uint32_t>& g_recorded_draws = g_recorded.count;
static std::atomic<uint32_t> g_fence_address{0};  // guest physical, where the GPU writes the fence
static constexpr uint32_t kDevFence = 11036;      // next fence value (InsertFence 8380E440)
static constexpr uint32_t kDevFenceDone = 11024;  // -> where the GPU writes the completed fence
static struct {
  uint64_t copies = 0, bytes = 0, waits = 0, wait_timeouts = 0, over_budget = 0;
  double wait_ms = 0;
} g_copy_stats;

static void FenceReached(uint32_t value) {
  std::unique_lock lock(g_copy_mutex);
  DrainIncomingCopies();
  bool frame_wait_timed_out = false;
  while (!g_pending_copies.empty() && int32_t(value - g_pending_copies.front().fence) >= 0) {
    const PendingCopy& p = g_pending_copies.front();
    if (p.frame < g_copy_floor) {
      g_pending_copies.pop_front();
      continue;
    }
    // Being read right now (or --mgsv_native_fence_wait: handed to the renderer, not read yet): the
    // GPU is not done before the renderer. Waiting also covers textures, which are never copied.
    // Never for the frame the game is still building: it may itself wait on this fence (loading
    // screens poll queries), and the renderer cannot record that frame before its Swap.
    // Being recorded: a draw reads its guest data (vertices, indices, textures) when it is recorded,
    // so only a draw the renderer has not reached yet must wait, and only until it is reached.
    // (Waiting for the whole frame stalled the GPU, and with it the game, for ~10 ms a time.)
    if (p.frame == g_recording && !REXCVAR_GET(mgsv_native_fence_wait)) {
      if (g_recorded_draws.load(std::memory_order_acquire) > p.draw) {
        g_pending_copies.pop_front();
        continue;
      }
      uint64_t frame = p.frame;
      uint32_t draw = p.draw;
      auto start = std::chrono::steady_clock::now();
      g_copy_stats.waits++;
      bool reached = false;
      while (!(reached = g_recording != frame || g_recorded_draws.load(std::memory_order_acquire) > draw)) {
        if (std::chrono::steady_clock::now() - start > std::chrono::milliseconds(REXCVAR_GET(mgsv_native_fence_wait_ms))) break;
        lock.unlock();
        std::this_thread::sleep_for(std::chrono::microseconds(50));
        lock.lock();
      }
      if (!reached) g_copy_stats.wait_timeouts++;
      g_copy_stats.wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      if (!reached) break;
      continue;  // re-evaluate the front: it may have been recorded and popped meanwhile
    }
    if (REXCVAR_GET(mgsv_native_fence_wait) && REXCVAR_GET(mgsv_native_fence_wait_draw) &&
        p.frame < g_frame.load(std::memory_order_relaxed)) {
      // Until this draw is recorded (it read its vertices, indices and textures then), not until
      // its whole frame is: the later draws' fences hold the game off their memory meanwhile.
      // (Waiting for the whole frame cost the game ~8 ms a frame in the open world.)
      uint64_t frame = p.frame;
      uint32_t draw = p.draw;
      auto start = std::chrono::steady_clock::now();
      g_copy_stats.waits++;
      auto recorded = [&] {
        return g_recording == frame && g_recorded_draws.load(std::memory_order_acquire) > draw;
      };
      bool reached = false;
      while (!(reached = g_copy_floor > frame || recorded())) {
        if (std::chrono::steady_clock::now() - start > std::chrono::milliseconds(REXCVAR_GET(mgsv_native_fence_wait_ms))) break;
        if (g_recording == frame) {
          lock.unlock();
          std::this_thread::sleep_for(std::chrono::microseconds(50));
          lock.lock();
        } else {
          g_copy_cv.wait_for(lock, std::chrono::milliseconds(1));  // until its recording starts
        }
      }
      g_copy_stats.wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      if (!reached) {
        g_copy_stats.wait_timeouts++;
        if (frame != g_recording) goto copy;  // (the game waits on its own frame): copy
        break;
      }
      if (recorded()) g_pending_copies.pop_front();
      continue;  // a finished frame's entries are popped at the top
    }
    if (p.frame == g_recording ||
        (REXCVAR_GET(mgsv_native_fence_wait) && p.frame < g_frame.load(std::memory_order_relaxed))) {
      uint64_t frame = p.frame;
      // After a timeout, copy the rest of this fence's queued draws in one pass.
      if (!frame_wait_timed_out) {
        auto start = std::chrono::steady_clock::now();
        g_copy_stats.waits++;
        frame_wait_timed_out = !g_copy_cv.wait_for(
            lock, std::chrono::milliseconds(REXCVAR_GET(mgsv_native_fence_wait_ms)), [&] { return g_copy_floor > frame; });
        if (frame_wait_timed_out) g_copy_stats.wait_timeouts++;
        g_copy_stats.wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      }
      if (g_copy_floor <= frame) {
        if (frame != g_recording) goto copy;  // timed out (the game waits on its own frame): copy
        break;
      }
      continue;
    }
  copy:
    // Inline draws own their geometry. Their fences still protect textures.
    if (p.is_inline) {
      g_pending_copies.pop_front();
      continue;
    }
    // The draw guard keeps the bytes instead, by the page and only when the game does write them
    // again: no copy of every fenced draw (3-5 MB a frame in the open world, 96-256 MB held on the
    // iPhone at worst), and no copy cut short (the one-frame sun loss of 12-03).
    if (draw_guard::Enabled() && !REXCVAR_GET(mgsv_native_fence_copy_with_guard)) {
      for (const auto& sb : p.streams)
        if (sb.address && sb.size) draw_guard::Fenced(sb.address, sb.size, p.frame, p.draw);
      if (p.indexed && p.index_address) draw_guard::Fenced(p.index_address, p.index_size, p.frame, p.draw);
      g_pending_copies.pop_front();
      continue;
    }
    int budget_mb = REXCVAR_GET(mgsv_native_fence_copy_budget_mb);
#if defined(__APPLE__) && TARGET_OS_IPHONE
    if (budget_mb < 0) {  // half of what is available, in MB, read at most every 50 ms
      static int available_half_mb = 96;
      static auto read_at = std::chrono::steady_clock::time_point{};
      if (const auto now = std::chrono::steady_clock::now(); now >= read_at) {
        // At most 256 MB: past that the arenas' blocks (each doubles when it fills) stopped fitting
        // in the address space and a copy's allocation failed (12-02, a crash while driving).
        available_half_mb = std::clamp<int>(int(os_proc_available_memory() >> 21), 96, 256);
        read_at = now + std::chrono::milliseconds(50);
      }
      budget_mb = available_half_mb;
    }
#endif
    if (budget_mb > 0) {
      // Memory held, not bytes used (a few frames at most). An arena doubles when it fills, so this
      // frame's arena past half full counts at its next size: with 96 MB no arena passes 64 MB.
      size_t held = 0;
      for (const auto& [frame, arena] : g_fence_arenas) {
        held += arena.capacity();
        if (frame == p.frame && arena.size() > arena.capacity() / 2) held += arena.capacity();
      }
      if (held > (size_t(budget_mb) << 20)) {
        g_copy_stats.over_budget++;
        g_pending_copies.pop_front();
        continue;
      }
    }
    {
      FenceCopy c;
      c.d.indexed = p.indexed, c.d.index32 = p.index32, c.d.base_vertex = p.base_vertex;
      c.d.start = p.start, c.d.count = p.count, c.d.index_address = p.index_address, c.d.index_size = p.index_size;
      std::copy(std::begin(p.streams), std::end(p.streams), c.d.streams);
      auto found = g_fence_arenas.find(p.frame);
      if (found == g_fence_arenas.end()) {
        found = g_fence_arenas.emplace(p.frame, ByteArena{nullptr}).first;
        if (!g_spare_fence_arenas.empty()) {
          found->second = std::move(g_spare_fence_arenas.back());
          g_spare_fence_arenas.pop_back();
        }
      }
      ByteArena& arena = found->second;
      const size_t before = arena.size();
      SnapshotDrawData(c.d, arena);
      if (c.d.snap_vertices) {
        g_copy_stats.copies++;
        g_copy_stats.bytes += arena.size() - before;
        g_fence_copies[{p.frame, p.draw}] = std::move(c);
      }
    }
    g_pending_copies.pop_front();
  }
}

void ApplyFenceCopies(FramePacket& f) {
  std::lock_guard lock(g_copy_mutex);
  g_recording = f.index;
  g_recorded_draws.store(0, std::memory_order_release);
  // This frame's arena becomes the packet's; the packet's previous one (and those of frames that
  // were never recorded) go back to the spares.
  f.fence_arena.clear();
  for (auto it = g_fence_arenas.begin(); it != g_fence_arenas.end() && it->first <= f.index;
       it = g_fence_arenas.erase(it)) {
    if (it->first == f.index) std::swap(f.fence_arena, it->second);
    it->second.clear();
    // A burst's big arena is let go (the next burst grows a new one) rather than kept for good.
    if (g_spare_fence_arenas.size() < 4 && it->second.capacity() <= (size_t(32) << 20))
      g_spare_fence_arenas.push_back(std::move(it->second));
  }
  constexpr uint32_t kFenceBit = FramePacket::kFenceBit;
  for (auto it = g_fence_copies.begin(); it != g_fence_copies.end() && it->first.first <= f.index;
       it = g_fence_copies.erase(it)) {
    if (it->first.first != f.index || it->first.second >= f.draws.size()) continue;
    DrawCommand& d = f.draws[it->first.second];
    const FenceCopy& c = it->second;
    if (d.snap_vertices) continue;
    d.snap_first = c.d.snap_first;
    d.snap_vertices = c.d.snap_vertices;
    for (uint32_t s = 0; s < kMaxStreams; s++) {
      d.snap_stream[s] = c.d.snap_stream[s] | kFenceBit;
      d.snap_stream_bytes[s] = c.d.snap_stream_bytes[s];
    }
    d.snap_index = c.d.snap_index | kFenceBit;
    d.snap_index_size = c.d.snap_index_size;
  }
}

// Only ever forward within a frame (ApplyFenceCopies starts it at 0): with record workers the
// count comes from several threads, each for the stretch of the frame it recorded.
void DrawsRecorded(uint32_t count) {
  uint32_t seen = g_recorded_draws.load(std::memory_order_relaxed);
  while (seen < count && !g_recorded_draws.compare_exchange_weak(seen, count, std::memory_order_release,
                                                                 std::memory_order_relaxed)) {
  }
}

#if defined(__APPLE__) && TARGET_OS_IPHONE
// Big allocations, with who made them (11-27): two long runs had CPU memory (malloc) jump by
// 250-420 MB within a second, once followed by the end of the run (jetsam, no report), and nothing
// the renderer counts moved. With --mgsv_native_big_alloc_mb=N every allocation of N MB or more is
// kept with its thread and call stack (the hook runs inside malloc: no allocation, no lock, no
// logging there) and logged on the next frame; allocations of 1 MB or more are summed for the
// watch line. Off by default.
REXCVAR_DEFINE_INT32(mgsv_native_big_alloc_mb, 0, "MGSV",
                     "iPhone: log allocations of this many MB or more with their call stack (0: off)");
namespace big_alloc {
constexpr int kFrames = 16;
constexpr uint32_t kRing = 64;
struct Entry {
  uint64_t size, tid, us;
  int frames;
  char name[16];
  void* pcs[kFrames];
  std::atomic<uint32_t> ready;  // the entry's number + 1 once written
};
Entry g_ring[kRing];
std::atomic<uint32_t> g_next{0};
uint32_t g_shown = 0;
std::atomic<uint64_t> g_threshold{~0ull};
std::atomic<uint64_t> g_mb_bytes{0}, g_mb_count{0};  // allocations of 1 MB or more since the last read
using Logger = void (*)(uint32_t type, uintptr_t a1, uintptr_t a2, uintptr_t a3, uintptr_t result, uint32_t skip);
}  // namespace big_alloc
extern "C" big_alloc::Logger malloc_logger;  // libmalloc; what the allocation tools hook

namespace big_alloc {
void Hook(uint32_t type, uintptr_t, uintptr_t a2, uintptr_t a3, uintptr_t result, uint32_t) {
  if (!(type & 2) || !result) return;              // MALLOC_LOG_TYPE_ALLOCATE
  const uint64_t size = (type & 4) ? a3 : a2;      // realloc (ALLOCATE | DEALLOCATE): a3 = new size
  if (size < (1u << 20)) return;
  g_mb_bytes.fetch_add(size, std::memory_order_relaxed);
  g_mb_count.fetch_add(1, std::memory_order_relaxed);
  if (size < g_threshold.load(std::memory_order_relaxed)) return;
  const uint32_t n = g_next.fetch_add(1, std::memory_order_relaxed);
  Entry& e = g_ring[n % kRing];
  e.ready.store(0, std::memory_order_relaxed);
  e.size = size;
  pthread_threadid_np(nullptr, &e.tid);
  e.name[0] = 0;
  pthread_getname_np(pthread_self(), e.name, sizeof(e.name));
  e.us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
  e.frames = backtrace(e.pcs, kFrames);
  e.ready.store(n + 1, std::memory_order_release);
}

// Frame thread: installs the hook once (and checks that it sees allocations), then logs what it
// caught since the last call.
void Poll() {
  static bool installed = false;
  const int mb = REXCVAR_GET(mgsv_native_big_alloc_mb);
  if (!installed) {
    if (mb <= 0) return;
    installed = true;
    g_threshold.store(uint64_t(mb) << 20, std::memory_order_relaxed);
    malloc_logger = Hook;
    // The test allocation goes through a volatile pointer and is touched: the compiler removes an
    // unused malloc/free pair (it did in the first build, and the line said the hook saw nothing).
    static void* (*volatile do_malloc)(size_t) = std::malloc;
    const uint32_t before = g_next.load(std::memory_order_acquire);
    void* probe = do_malloc((size_t(mb) << 20) + 4096);
    if (probe) static_cast<volatile char*>(probe)[0] = 1;
    std::free(probe);
    const bool works = g_next.load(std::memory_order_acquire) != before;
    REXLOG_INFO("[native] big allocations: logging those of {} MB or more ({})", mb,
                works ? "the hook saw the test allocation" : "the hook saw no test allocation");
    g_shown = g_next.load(std::memory_order_acquire);  // not the test allocation
    return;
  }
  const uint32_t next = g_next.load(std::memory_order_acquire);
  if (next - g_shown > kRing) g_shown = next - kRing;
  for (int logged = 0; g_shown != next && logged < 8; g_shown++, logged++) {
    Entry& e = g_ring[g_shown % kRing];
    if (e.ready.load(std::memory_order_acquire) != g_shown + 1) break;  // still being written
    std::string stack;
    for (int i = 2; i < e.frames; i++) {  // 0, 1: the hook and libmalloc
      Dl_info info{};
      if (dladdr(e.pcs[i], &info) && info.dli_fbase) {
        const char* file = info.dli_fname ? std::strrchr(info.dli_fname, '/') : nullptr;
        stack += fmt::format(" {}+{:X}", file ? file + 1 : "?",
                             uintptr_t(e.pcs[i]) - uintptr_t(info.dli_fbase));
        if (info.dli_sname) stack += fmt::format("({})", info.dli_sname);
      } else {
        stack += fmt::format(" {:X}", uintptr_t(e.pcs[i]));
      }
    }
    const uint64_t now_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch())
                                         .count());
    REXLOG_INFO("[native] big allocation: {} MB on {} ({}), {} ms ago:{}", e.size >> 20,
                e.name[0] ? e.name : "a thread", e.tid, (now_us - e.us) / 1000, stack);
  }
}
}  // namespace big_alloc

// Where the CPU time went since the last call: the busiest threads, in % of one core (the phone
// has two performance cores; the game's main and render threads, the recorder and the submitter
// all want one).
static void LogThreadCpu(uint64_t frame) {
  static std::unordered_map<uint64_t, uint64_t> last;  // thread id -> CPU microseconds
  static auto last_time = std::chrono::steady_clock::now();
  static bool first = true;  // the first call only takes the readings (no interval to report yet)
  thread_act_array_t threads = nullptr;
  mach_msg_type_number_t count = 0;
  if (task_threads(mach_task_self(), &threads, &count) != KERN_SUCCESS) return;
  const auto now = std::chrono::steady_clock::now();
  const double wall_us = std::max(1.0, std::chrono::duration<double, std::micro>(now - last_time).count());
  last_time = now;
  struct Row {
    uint64_t us;
    char name[40];
  };
  std::vector<Row> rows;
  std::unordered_map<uint64_t, uint64_t> seen;
  uint64_t total = 0;
  for (mach_msg_type_number_t i = 0; i < count; i++) {
    thread_basic_info_data_t basic{};
    mach_msg_type_number_t bn = THREAD_BASIC_INFO_COUNT;
    thread_identifier_info_data_t id{};
    mach_msg_type_number_t in = THREAD_IDENTIFIER_INFO_COUNT;
    if (thread_info(threads[i], THREAD_BASIC_INFO, thread_info_t(&basic), &bn) == KERN_SUCCESS &&
        thread_info(threads[i], THREAD_IDENTIFIER_INFO, thread_info_t(&id), &in) == KERN_SUCCESS) {
      const uint64_t us = uint64_t(basic.user_time.seconds + basic.system_time.seconds) * 1000000ull +
                          uint64_t(basic.user_time.microseconds + basic.system_time.microseconds);
      seen[id.thread_id] = us;
      auto was = last.find(id.thread_id);
      const uint64_t used = was == last.end() ? us : us > was->second ? us - was->second : 0;
      if (used) {
        Row row{used, {}};
        if (pthread_t p = pthread_from_mach_thread_np(threads[i])) pthread_getname_np(p, row.name, sizeof(row.name));
        if (!row.name[0])
          std::snprintf(row.name, sizeof(row.name), "thread %llx", static_cast<unsigned long long>(id.thread_id));
        rows.push_back(row);
        total += used;
      }
    }
    mach_port_deallocate(mach_task_self(), threads[i]);
  }
  vm_deallocate(mach_task_self(), vm_address_t(threads), count * sizeof(thread_act_t));
  last.swap(seen);
  if (first) {
    first = false;
    return;
  }
  std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.us > b.us; });
  std::string list;
  for (size_t i = 0; i < rows.size() && i < 14; i++)
    list += fmt::format("{}{} {:.0f}", i ? ", " : "", rows[i].name, double(rows[i].us) / wall_us * 100.0);
  REXLOG_INFO("[native] threads at frame {}: {} threads used {:.0f}% of one core since the last line: {}", frame, count,
              double(total) / wall_us * 100.0, list);
}
#endif

void FenceCopiesRecorded(uint64_t frame) {
  draw_guard::Recorded(frame);  // its guest memory has been read
  {
    std::lock_guard lock(g_copy_mutex);
    g_recording = ~0ull;
    g_copy_floor = frame + 1;
    DrainIncomingCopies();
    while (!g_pending_copies.empty() && g_pending_copies.front().frame <= frame) g_pending_copies.pop_front();
#if defined(__APPLE__) && TARGET_OS_IPHONE
    // What the system reports, as it happens (thermal state changes, memory warnings), and while
    // the phone is hot or short of memory a short line every 30 frames: three long runs ended
    // with no report (11-27) and the memory line every 120 frames left the last seconds unseen.
    static const char* kThermalName[] = {"nominal", "fair", "serious", "critical"};
    big_alloc::Poll();
    // The thermal state every 30 s at warning level as well (changes alone left a steady state unseen).
    static auto next_thermal = std::chrono::steady_clock::now();
    if (const auto now = std::chrono::steady_clock::now(); now >= next_thermal) {
      next_thermal = now + std::chrono::seconds(30);
      REXLOG_WARN("[native] iOS: thermal state {} (available {} MB)",
                  kThermalName[std::clamp(mgsv_ios_thermal_state(), 0, 3)], os_proc_available_memory() >> 20);
    }
    mgsv_ios_watch_system([](int kind, int value) {
      if (kind == 0)
        REXLOG_WARN("[native] iOS: thermal state now {} (available {} MB)", kThermalName[std::clamp(value, 0, 3)],
                    os_proc_available_memory() >> 20);
      else
        REXLOG_INFO("[native] iOS: memory warning (available {} MB)", os_proc_available_memory() >> 20);
    });
    // Once a second (by the clock: a slow GPU made 30 frames 7 s on 11-27, and the end came within
    // 9 s of a 420 MB jump that the line did not split up).
    static auto last_watch = std::chrono::steady_clock::now();
    if (const auto now = std::chrono::steady_clock::now();
        now - last_watch >= std::chrono::seconds(1) &&
        (mgsv_ios_thermal_state() >= 2 || os_proc_available_memory() < (uint64_t(700) << 20))) {
      last_watch = now;
      task_vm_info_data_t vm{};
      mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
      if (task_info(mach_task_self(), TASK_VM_INFO, task_info_t(&vm), &n) == KERN_SUCCESS) {
        malloc_statistics_t ms{};
        malloc_zone_statistics(nullptr, &ms);
        const uint64_t big_bytes = big_alloc::g_mb_bytes.exchange(0, std::memory_order_relaxed);
        const uint64_t big_count = big_alloc::g_mb_count.exchange(0, std::memory_order_relaxed);
        REXLOG_INFO("[native] watch at frame {}: footprint {} MB, available {} MB, Metal {} MB, malloc {} MB, "
                    "compressed {} MB, resident {} MB (file {} MB), thermal {}{}",
                    frame, vm.phys_footprint >> 20, os_proc_available_memory() >> 20, MetalAllocatedBytes() >> 20,
                    ms.size_in_use >> 20, vm.compressed >> 20, vm.resident_size >> 20, vm.external >> 20,
                    kThermalName[std::clamp(mgsv_ios_thermal_state(), 0, 3)],
                    malloc_logger ? fmt::format("; {} allocations of 1 MB+ ({} MB) since the last line", big_count,
                                                big_bytes >> 20)
                                  : std::string());
      }
    }
#endif
    // (a Mac logs it every 100 s: TASK_VM_INFO walks the whole VM map, the guest's 4 GB of mappings
    // among it, and cost a frame's worth of time every 120 frames: a hitch every 1.7 s at 72 fps)
#if TARGET_OS_IPHONE
    if (frame % 120 == 0) {
#else
    if (frame % 7200 == 0) {
#endif
      // phys_footprint is what jetsam counts; os_proc_available_memory is the headroom left (iOS).
      task_vm_info_data_t vm{};
      mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
      if (task_info(mach_task_self(), TASK_VM_INFO, task_info_t(&vm), &n) == KERN_SUCCESS) {
#if TARGET_OS_IPHONE
        malloc_statistics_t ms{};
        malloc_zone_statistics(nullptr, &ms);
        // Thermal state (NSProcessInfo: 0 nominal .. 3 critical): a hot phone throttles the GPU 2x+.
        static const char* kThermal[] = {"nominal", "fair", "serious", "critical"};
        // Faults and page-ins since the last line: the guest memory is a file-backed shared mapping
        // here (the sandbox denies shm_open), so pages the system evicted come back from flash.
        // "file" is resident file-backed memory (the guest memory among it).
        static task_events_info_data_t last_ev{};
        task_events_info_data_t ev{};
        mach_msg_type_number_t en = TASK_EVENTS_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_EVENTS_INFO, task_info_t(&ev), &en) != KERN_SUCCESS) ev = last_ev;
        int charging = 0;
        const int battery = mgsv_ios_battery(&charging);
        REXLOG_INFO("[native] memory at frame {}: footprint {} MB, available {} MB, compressed {} MB; Metal {} MB, "
                    "malloc {} MB; thermal {}; resident {} MB (file {} MB); since the last line {} faults, {} "
                    "page-ins; battery {}%{}",
                    frame, vm.phys_footprint >> 20, os_proc_available_memory() >> 20, vm.compressed >> 20,
                    MetalAllocatedBytes() >> 20, ms.size_in_use >> 20,
                    kThermal[std::clamp(mgsv_ios_thermal_state(), 0, 3)], vm.resident_size >> 20, vm.external >> 20,
                    ev.faults - last_ev.faults, ev.pageins - last_ev.pageins, battery, charging ? " (charging)" : "");
        last_ev = ev;
        LogThreadCpu(frame);
#else
        REXLOG_INFO("[native] memory at frame {}: footprint {} MB, compressed {} MB, Metal {} MB, arena {} MB", frame, vm.phys_footprint >> 20,
                    vm.compressed >> 20, MetalAllocatedBytes() >> 20, g_arena_peak.load() >> 20);  // MGSV: include Metal usage and peak arena capacity.
#endif
      }
    }
    if (frame % 300 == 0) {
      auto& st = g_copy_stats;
      hud::SetFenceCopies(st.bytes, 300);
      REXLOG_INFO("[native] fence copies per 300 frames: {} draws ({} KB, {} more not copied: over the budget), "
                  "GPU waited for the renderer {} times ({:.1f} ms, {} timeouts), {} queued; packet arenas grew {} "
                  "times ({} MB moved); {} copies dropped (no memory for the arena)",
                  st.copies, st.bytes / 1024, st.over_budget, st.waits, st.wait_ms, st.wait_timeouts,
                  g_pending_copies.size(), g_arena_grows.exchange(0), g_arena_grow_bytes.exchange(0) >> 20,
                  g_snapshot_alloc_failures.exchange(0));
      st = {};
    }
  }
  g_copy_cv.notify_all();
}

// Constant bytes per kind (fetch, vs, ps): {compared, copied}, logged every 300 frames.
static uint64_t g_copy_bytes[3][2];

// CaptureSample of a buffer, once a frame per buffer (draws reuse the meshes': 3-5 draws of each
// across the G-buffer and the shadow cascades): reused while no write fault reached its pages
// (draw_guard protects them from its first draw on). Its 16 cache misses were ~20% of the game's
// render thread.
// With draw_guard the sample also holds across frames while the pages' write epochs stand (the
// draw's pages are protected before it is taken, and a write or an early release moves the epochs):
// most meshes are never rewritten, and sampling them once a frame was still 14% of that thread in
// a busy street (12-06). Taken again every kSampleFrames all the same, so a write that reached the
// memory without a fault could only keep a stale sample that long.
// Without draw_guard (the iPhone) the memo still holds within a frame: a buffer rewritten between
// two of its draws then fails the later draw's torn check (ValidateBuffer), which keeps the old copy
// for that frame, the same as a rewrite after the draw. (--mgsv_native_sample_memo_unguarded)
static std::atomic<uint64_t> g_sample_reads{0};  // CaptureSample calls from SampleOnce (the A/B log)
#if defined(__APPLE__)
static std::atomic<mach_port_t> g_game_render_thread{0};
#endif
uint64_t SampleReads() { return g_sample_reads.load(std::memory_order_relaxed); }
// Why SampleOnce read the buffer: 0 reused, 1 another buffer in its slot, 2 not write-protected
// (now or when it was taken), 3 written since, 4 too old, 5 below the tracked range.
static std::atomic<uint64_t> g_sample_why[6];
void SampleReasons(uint64_t out[6]) {
  for (int i = 0; i < 6; i++) out[i] = g_sample_why[i].exchange(0, std::memory_order_relaxed);
}
double GameRenderThreadCpuMs() {
#if defined(__APPLE__)
  const mach_port_t t = g_game_render_thread.load(std::memory_order_relaxed);
  thread_basic_info_data_t info;
  mach_msg_type_number_t count = THREAD_BASIC_INFO_COUNT;
  if (!t || thread_info(t, THREAD_BASIC_INFO, thread_info_t(&info), &count) != KERN_SUCCESS) return 0;
  return (info.user_time.seconds + info.system_time.seconds) * 1000.0 +
         (info.user_time.microseconds + info.system_time.microseconds) / 1000.0;
#else
  return 0;
#endif
}

// Also the buffer's draw_guard::Use (write-protected until the renderer has read it). `generation`:
// draw_guard::Generation() read before the draw's first buffer. A repeat draw of the buffer in the
// same frame with the generation unmoved skips the Use and the two per-page checks (meshes are
// drawn 3-5 times a frame; the three loops over a 256 KB buffer's 64 pages were per draw).
static uint32_t SampleOnce(uint32_t physical, uint32_t size, uint64_t generation) {
  const uint8_t* p = REX_KERNEL_MEMORY()->TranslatePhysical(physical);
  const bool guarded = draw_guard::Enabled();
  const uint64_t frame = g_frame.load(std::memory_order_relaxed);
  if (!REXCVAR_GET(mgsv_native_sample_memo) || (!guarded && !REXCVAR_GET(mgsv_native_sample_memo_unguarded)) ||
      size > (2u << 20)) {
    if (guarded) draw_guard::Use(physical, size, frame);
    return CaptureSample(p, size);
  }
  struct Entry {
    uint32_t physical = 0, size = 0, sample = 0;
    uint64_t frame = ~0ull, epochs = 0;
    bool tracked = false;
    uint64_t used_frame = ~0ull, used_generation = 0;  // the last Use: its frame, the generation before it
  };
  // 32768 slots: with 4096 a busy street's ~3000 buffers evicted each other, a third of all reads.
  static thread_local std::vector<Entry> memo(32768);
  Entry& e = memo[(((physical >> 4) * 2654435761u) ^ (size * 40503u)) >> 17];  // (the top 15 bits)
  const bool early = REXCVAR_GET(mgsv_native_sample_memo_early);
  if (guarded) {
    if (early && REXCVAR_GET(mgsv_native_use_memo) && e.physical == physical && e.size == size &&
        e.used_frame == frame && e.used_generation == generation) {
      g_sample_why[0].fetch_add(1, std::memory_order_relaxed);
      return e.sample;
    }
    draw_guard::Use(physical, size, frame);
  }
  const uint64_t epochs = guarded ? draw_guard::WriteEpochs(physical, size) : 0;
  constexpr uint64_t kSampleFrames = 16;
  // With the guard a sample stands only for memory that is protected (and was when it was taken):
  // a frame's own pages are protected at its swap, so a mesh's first frame samples it at each draw
  // and the later frames reuse that; the game's dynamic buffers are sampled at each draw.
  const bool tracked = !guarded || draw_guard::Protected(physical, size);
  const bool across = guarded && REXCVAR_GET(mgsv_native_sample_memo_frames);
  // Within a frame the sample is reused before the pages are protected too (they are from the
  // frame's swap on): the game does not rewrite a range an unfenced draw of the frame still reads
  // (the real GPU reads it later as well), and past a fence the pages are protected at once, so
  // the write moves the epochs. That reuse is what the iPhone ran without the guard. Across frames
  // only memory that was protected both times.
  if (e.physical == physical && e.size == size && e.epochs == epochs &&
      ((e.frame == frame && (early || (tracked && e.tracked))) ||
       (across && tracked && e.tracked && frame - e.frame < kSampleFrames))) {
    g_sample_why[0].fetch_add(1, std::memory_order_relaxed);
    e.used_frame = frame, e.used_generation = generation;
    return e.sample;
  }
  g_sample_why[e.physical != physical || e.size != size ? 1
               : physical < 0x01000000 ? 5
               : !tracked || !e.tracked ? 2
               : e.epochs != epochs ? 3 : 4].fetch_add(1, std::memory_order_relaxed);
  g_sample_reads.fetch_add(1, std::memory_order_relaxed);
  e = {physical, size, CaptureSample(p, size), frame, epochs, tracked, frame, generation};
  return e.sample;
}

static DrawCommand* RecordDraw(uint32_t device, bool indexed, uint32_t primitive, int32_t base_vertex,
                               uint32_t start, uint32_t count, bool is_inline = false) {
  FlushIndexedVertices();
  if (!Active()) return nullptr;
  if (REXCVAR_GET(mgsv_native_pm4_scan)) {
    FlushInlineConstants();
    uint8_t vs[256 * 16];
    std::memcpy(vs, Guest(device) + d3d::kDevVsConstants, sizeof(vs));
    for (uint32_t i = 0; i < 256; i++)
      if (g_inline_consts.valid[0][i]) std::memcpy(vs + 16 * i, g_inline_consts.data[0][i], 16);
    pm4scan::OnDraw(WritePointer(device), ShaderHash(g_bound.vertex_shader), vs);
  }
  const uint8_t* dev = Guest(device);
  DrawCommand d;
  d.indexed = indexed;
  d.is_inline = is_inline;
  d.primitive = primitive;
  d.base_vertex = base_vertex;
  d.start = start;
  d.count = count;
  // The shaders the device holds, as the draw reads them: the Set*Shader hooks are not the only
  // writers. Outdoors 28 scenery draws a frame (5106-index meshes) bound their pixel shader another
  // way, so the hooked value was a depth pass's null shader and they came out depth-only.
  uint32_t vertex_shader = be32(dev + d3d::kDevVertexShader), pixel_shader = be32(dev + d3d::kDevPixelShader);
  if (!vertex_shader) vertex_shader = g_bound.vertex_shader;
  d.vs_hash = ShaderHash(vertex_shader);
  d.ps_hash = ShaderHash(pixel_shader);
  d.ps_ucode_hash = ShaderUcodeHash(pixel_shader);
  d.regs = g_packet.Push(dev + kRegShadowBegin, kRegShadowSize);
  {
    // RB_MODECONTROL in the device shadow lags: D3D derives it while flushing the draw, after this
    // snapshot. another title's light volumes follow a depth-only stencil pass and still read 5 (depth only)
    // although they write color (mask 0007, a lighting pixel shader, additive blend), so the
    // lights were dropped. Depth-only draws always have mask 0 and no pixel shader.
    // MGSV needs this too: Fox's light volumes reach native with mode 5 and a colour mask, and
    // without the rewrite the light buffer stays black. MGSV_NO_MODECONTROL_FIX=1 turns it off.
    static const bool modecontrol_fix = std::getenv("MGSV_NO_MODECONTROL_FIX") == nullptr;
    uint8_t* shadow = g_packet.arena.data() + d.regs;
    if (modecontrol_fix && (xenos_regs::Read(shadow, xenos_regs::RB_MODECONTROL) & 7) == 5 && d.ps_hash &&
        (xenos_regs::Read(shadow, xenos_regs::RB_COLOR_MASK) & 0xFFFF) != 0) {
      uint32_t mode = xenos_regs::Read(shadow, xenos_regs::RB_MODECONTROL);
      xenos_regs::Write(shadow, xenos_regs::RB_MODECONTROL, (mode & ~7u) | 4);
    }
  }
  // Consecutive draws mostly repeat the previous draw's constants and fetch constants: share its
  // block instead (the replay then skips the byte swap and texture lookups by offset). Compared
  // before copying: pushing 10 KB a draw and taking it back cost ~8% of the game thread.
  const DrawCommand* prev = g_packet.draws.empty() ? nullptr : &g_packet.draws.back();
  // Blocks keep their full size (the renderer reads them by offset), but only the registers the
  // shaders read are copied and compared (the rest of a block is undefined).
  auto push_or_share = [](const uint8_t* src, uint32_t size, const uint32_t* previous, int kind) {
    g_copy_bytes[kind][0] += size;
    if (previous && std::memcmp(src, g_packet.At(*previous), size) == 0) return *previous;
    g_copy_bytes[kind][1] += size;
    return g_packet.Push(src, size);
  };
  d.fetch = push_or_share(dev + d3d::kDevFetchConstants, kFetchSize, prev ? &prev->fetch : nullptr, 0);
  FlushInlineConstants();
  // Constants the D3D shadow does not hold yet (written by inline PM4 packets) are patched in.
  auto push_constants = [&](uint32_t bank, const uint8_t* shadow, const ConstantUse& use, const uint32_t* previous) {
    const uint8_t* src = shadow;
    alignas(16) uint8_t patched[kAluSize];
    if (g_inline_consts.any) {
      for (const auto& run : use.runs) std::memcpy(patched + 16 * run.first, shadow + 16 * run.first, 16 * run.count);
      for (const auto& run : use.runs)
        for (uint32_t i = run.first; i < uint32_t(run.first + run.count); i++)
          if (g_inline_consts.valid[bank][i]) std::memcpy(patched + 16 * i, g_inline_consts.data[bank][i], 16);
      src = patched;
    }
    // A worker command buffer runs on top of the main device's constants: registers the worker
    // never set (zero in its shadow) keep the main device's values. Fox's foliage and ground-patch
    // shaders read the camera position (VS c20) that only the main device sets; with 0 the grass
    // landed ~200 m away and was clipped. (MGSV_NO_CONST_INHERIT=1: off)
    static const bool no_inherit = std::getenv("MGSV_NO_CONST_INHERIT") != nullptr;
    if (!no_inherit && g_main_device && device != g_main_device) {
      static const uint8_t kZero[16] = {};
      const uint8_t* main = Guest(g_main_device) + (bank ? d3d::kDevPsConstants : d3d::kDevVsConstants);
      for (const auto& run : use.runs)
        for (uint32_t i = run.first; i < uint32_t(run.first + run.count); i++) {
          if (std::memcmp(src + 16 * i, kZero, 16) != 0 || std::memcmp(main + 16 * i, kZero, 16) == 0) continue;
          if (src != patched) {
            for (const auto& r2 : use.runs) std::memcpy(patched + 16 * r2.first, src + 16 * r2.first, 16 * r2.count);
            src = patched;
          }
          std::memcpy(patched + 16 * i, main + 16 * i, 16);
          g_consts_from_main++;
        }
    }
    uint32_t bytes = 0;
    for (const auto& run : use.runs) bytes += 16 * run.count;
    g_copy_bytes[1 + bank][0] += bytes;
    if (previous) {
      const uint8_t* old = g_packet.At(*previous);
      bool same = true;
      for (const auto& run : use.runs)
        if (std::memcmp(src + 16 * run.first, old + 16 * run.first, 16 * run.count) != 0) {
          same = false;
          break;
        }
      if (same) return *previous;
    }
    g_copy_bytes[1 + bank][1] += bytes;
    uint32_t at = uint32_t(g_packet.arena.size());
    uint8_t* dst = g_packet.arena.Grow(kAluSize);
    for (const auto& run : use.runs) std::memcpy(dst + 16 * run.first, src + 16 * run.first, 16 * run.count);
    return at;
  };
  const ConstantUse& vs_use = ShaderConstants(vertex_shader);
  static const ConstantUse kNoConstants{0, {}, 0};
  const ConstantUse& ps_use = pixel_shader ? ShaderConstants(pixel_shader) : kNoConstants;
  d.vs_const_count = uint16_t(vs_use.count);
  d.ps_const_count = uint16_t(ps_use.count);
  d.vs_use = &vs_use;
  d.ps_use = &ps_use;
  d.vs_consts = push_constants(0, dev + d3d::kDevVsConstants, vs_use, prev ? &prev->vs_consts : nullptr);
  d.ps_consts = push_constants(1, dev + d3d::kDevPsConstants, ps_use, prev ? &prev->ps_consts : nullptr);
  // Predicated tiling: the game renders 2 tiles and its shaders offset screen reads by the tile
  // origin (g_psTiling.xy). Native draws the whole screen once, so the offset must be 0, or a
  // tile-2 draw reads everything 384 rows down (streaks and ghosts in the rain wetness pass).
  if (ps_use.tiling >= 0) {
    const uint32_t reg = 16u * uint32_t(ps_use.tiling);
    uint8_t* c = const_cast<uint8_t*>(g_packet.At(d.ps_consts)) + reg;
    if (be32(c) | be32(c + 4)) {
      if (prev && d.ps_consts == prev->ps_consts) {  // shared with the previous draw: copy first
        const uint32_t at = uint32_t(g_packet.arena.size());
        uint8_t* dst = g_packet.arena.Grow(kAluSize);
        std::memcpy(dst, g_packet.At(d.ps_consts), kAluSize);
        d.ps_consts = at;
        c = dst + reg;
      }
      std::memset(c, 0, 8);
    }
  }
  // --mgsv_native_dump_on_collapse: wind-animated tree leaf draws (VS AF15EF63) whose
  // _globalEntityScale (c232) has z = 0 collapse to a point (black tree "orbs"). OnCaptureSwap
  // requests a frame dump once that lasts (to compare with the emulator in shadow mode).
  if (REXCVAR_GET(mgsv_native_dump_on_collapse) && d.vs_hash == 0xAF15EF63BB4B093Full)
    (be32(g_packet.At(d.vs_consts) + 232 * 16 + 8) == 0 ? g_collapse.frame_bad : g_collapse.frame_good) = true;
  // The device's own field, as DrawIndexedVertices reads it: SetIndices (82E25228) is not the
  // only writer, so the hooked value can be stale.
  uint32_t index_buffer = be32(dev + d3d::kDevIndexBuffer);
  if (!index_buffer) index_buffer = g_bound.index_buffer;
  if (indexed && !d.is_inline && index_buffer) {
    const uint8_t* ib = Guest(index_buffer);
    d.index32 = (be32(ib) & d3d::kIndexBuffer32Flag) != 0;
    d.index_address = GuestPhysical(be32(ib + kResourceHeader));
    d.index_size = be32(ib + kResourceHeader + 4);
  }
  if (uint32_t decl = be32(dev + d3d::kDevVertexDeclaration)) {
    const uint8_t* p = Guest(decl);
    uint32_t n = std::min(be32(p + d3d::kDeclCount), kMaxVertexElements);
    for (uint32_t i = 0; i < n; i++) {
      const uint8_t* e = p + d3d::kDeclElements + 12 * i;
      d.elements[i] = {be16(e), be16(e + 2), be32(e + 4), e[8], e[9], e[10], 0};
    }
    d.element_count = n;
  }
  // MGSV: no declaration bound (Fox draws with an FVF only): the vertex shader's own fetches give it.
  if (!d.element_count && d.vs_hash) d.element_count = SynthesizedDecl(d.vs_hash, d.elements, kMaxVertexElements);
  if (!d.element_count && d.primitive == 4) {  // MGSV diagnostic: triangle draws without a declaration
    static std::atomic<uint32_t> tri_logged{0};
    if (tri_logged.fetch_add(1) < 6) {
      std::string st;
      for (uint32_t k = 0; k < kStreamCount; k++)
        if (g_bound.streams[k][0]) st += fmt::format(" s{}={:08X}+{}/{}", k, g_bound.streams[k][0], g_bound.streams[k][1], g_bound.streams[k][2]);
      std::string fc;
      for (uint32_t k = 0; k < 32; k++) {  // texture/vertex fetch constant slots with a vertex-type constant (type 3)
        const uint8_t* w = dev + d3d::kDevFetchConstants + 24 * k;
        for (uint32_t j = 0; j < 3; j++)
          if ((be32(w + 8 * j) & 3) == 3) fc += fmt::format(" f{}={:08X}/{:08X}", k * 3 + j, be32(w + 8 * j), be32(w + 8 * j + 4));
      }
      REXLOG_INFO("[native-probe] triangle draw without declaration: device {:08X} vs {:016X} count {} decl {:08X} fvf {:08X} "
                  "streams:{} vertex fetch constants:{}", device, d.vs_hash, d.count, be32(dev + d3d::kDevVertexDeclaration),
                  be32(dev + 12808), st, fc);
    }
  }
  if (!d.element_count) {  // MGSV diagnostic: draws without a vertex declaration
    static std::atomic<uint32_t> logged{0};
    if (logged.fetch_add(1) < 24)
      REXLOG_INFO("[native-probe] no vertex declaration: decl {:08X} vs {:016X} ps {:016X} prim {} count {} indexed {} "
                  "stream0 {:08X}/{} inline {}",
                  be32(dev + d3d::kDevVertexDeclaration), ShaderHash(vertex_shader), ShaderHash(g_bound.pixel_shader),
                  d.primitive, d.count, indexed, g_bound.streams[0][0], g_bound.streams[0][2], d.is_inline);
  }
  for (uint32_t s = 0; s < kStreamCount; s++) {
    if (uint32_t vb = g_bound.streams[s][0]) {
      const uint8_t* v = Guest(vb);
      // Vertex buffer: its fetch constant (address | type 3, endian | size in dwords).
      d.streams[s].address = GuestPhysical(be32(v + kResourceHeader) & 0xFFFFFFFC);
      // Fetch constant dword 1: endian in bits 0-1, size in dwords in bits 2-25.
      uint32_t word1 = be32(v + kResourceHeader + 4);
      d.streams[s].size = ((word1 >> 2) & 0x00FFFFFF) * 4;
      d.streams[s].endian = word1 & 3;
      d.streams[s].offset = g_bound.streams[s][1];
      d.streams[s].stride = g_bound.streams[s][2];
    }
  }
#if defined(__APPLE__)
  if (!g_game_render_thread.load(std::memory_order_relaxed)) g_game_render_thread.store(mach_thread_self());
#endif
  // Each buffer: write-protected until the renderer has read it (draw_guard::Use), then its
  // fingerprint (after the Use: one kept across frames stands for memory that was protected when
  // it was taken).
  const uint64_t generation = draw_guard::Generation();
  for (uint32_t s = 0; s < kStreamCount; s++)
    if (d.streams[s].address)
      d.streams[s].sample = SampleOnce(d.streams[s].address, d.streams[s].size, generation);
  if (d.indexed && d.index_address && !d.inline_index_size)
    d.index_sample = SampleOnce(d.index_address, d.index_size, generation);
  for (int i = 0; i < 4; i++) d.render_targets[i] = be32(dev + d3d::kDevRenderTargets + 4 * i);
  d.depth_stencil = be32(dev + d3d::kDevDepthStencil);
  if (REXCVAR_GET(mgsv_native_check_draw_data))
    d.data_hash = DrawDataHash(d, [](uint32_t a) { return REX_KERNEL_MEMORY()->TranslatePhysical(a); });
  if (REXCVAR_GET(mgsv_native_snapshot_draws)) {
    if (!d.is_inline) SnapshotDrawData(d, g_packet.arena);
  } else if (REXCVAR_GET(mgsv_native_fence_copy)) {
    // (Stored only when it changes, which is once: a store per draw kept the line in this
    // thread's hands, and the command processor reads it at every fence.)
    if (uint32_t done = be32(dev + kDevFenceDone)) {
      const uint32_t address = GuestPhysical(done);
      if (g_fence_address.load(std::memory_order_relaxed) != address) g_fence_address = address;
    }
    PendingCopy p{GuestFrame(), uint32_t(g_packet.draws.size()), be32(dev + kDevFence), d.indexed, d.index32,
                  d.is_inline, d.base_vertex, d.start, d.count, d.index_address, d.index_size, {}};
    std::copy(std::begin(d.streams), std::end(d.streams), p.streams);
    std::lock_guard lock(g_incoming_mutex);
    g_incoming_copies.push_back(p);
  }
  g_packet.commands.push_back({CommandKind::kDraw, uint32_t(g_packet.draws.size()), WritePointer(device)});
  NoteCaptured(g_packet.commands.back());
  if (g_main_device && device != g_main_device) {  // MGSV probe: worker device fields pointing at command memory
    static std::atomic<uint32_t> logged{0};
    if (logged.fetch_add(1) < 4) {
      std::string hits;
      for (uint32_t off = 0; off < 0x6000; off += 4) {
        const uint32_t v = be32(Guest(device) + off);
        if (v < 0x40000000) continue;
        const uint32_t p = GuestPhysical(v);
        if (p >= 0x1D600000 && p < 0x1D900000) hits += fmt::format(" +{:X}={:08X}", off, p);
      }
      REXLOG_INFO("[native-probe] worker device {:08X} pm4 {:08X}:{}", device, g_packet.commands.back().pm4, hits);
    }
  }
  g_packet.draws.push_back(d);
  g_last_draw = int64_t(g_packet.draws.size() - 1);
  g_last_draw_packet = g_cur;
  return &g_packet.draws.back();
}

// BeginVertices(dev, primitive, vertex count, stride) returns where the CPU writes the vertices
// (inside the command buffer); EndVertices(dev) closes the draw, so the data is copied there.
static thread_local int64_t g_inline_draw = -1;
static thread_local uint32_t g_inline_ptr = 0, g_inline_bytes = 0;

void OnBeginVertices(uint32_t device, uint32_t primitive, uint32_t count, uint32_t stride, uint32_t data) {
  g_inline_draw = -1;
  DrawCommand* d = RecordDraw(device, false, primitive, 0, 0, count, /*is_inline=*/true);
  if (!d || !data) return;
  d->streams[0] = {0, count * stride, 0, stride, 2};
  g_inline_draw = int64_t(g_packet.draws.size() - 1);
  g_inline_ptr = data;
  g_inline_bytes = count * stride;
}

void OnEndVertices() {
  if (g_inline_draw < 0 || size_t(g_inline_draw) >= g_packet.draws.size()) return;
  uint32_t at = g_packet.Push(Guest(g_inline_ptr), g_inline_bytes);
  auto& d = g_packet.draws[size_t(g_inline_draw)];
  d.inline_vertices = at;
  d.inline_size = g_inline_bytes;
  g_inline_draw = -1;
}

// BeginIndexedVertices(dev, primitive, base vertex, vertex count, index count, index format,
// stride, &indices, &vertices) hands the CPU two buffers in GPU ring memory and needs no End call:
// the data is complete by the next D3D call, so it is copied then (FlushIndexedVertices).
static thread_local int64_t g_up_draw = -1;
static thread_local uint32_t g_up_vertices = 0, g_up_vertex_bytes = 0, g_up_indices = 0, g_up_index_bytes = 0;

static void FlushIndexedVertices() {
  if (g_up_draw < 0) return;
  int64_t draw = g_up_draw;
  g_up_draw = -1;
  if (size_t(draw) >= g_packet.draws.size()) return;
  uint32_t vertices = g_packet.Push(Guest(g_up_vertices), g_up_vertex_bytes);
  uint32_t indices = g_packet.Push(Guest(g_up_indices), g_up_index_bytes);
  auto& d = g_packet.draws[size_t(draw)];
  d.inline_vertices = vertices;
  d.inline_size = g_up_vertex_bytes;
  d.inline_indices = indices;
  d.inline_index_size = g_up_index_bytes;
}

void OnBeginIndexedVertices(uint32_t device, uint32_t primitive, int32_t base_vertex, uint32_t vertex_count,
                            uint32_t index_count, uint32_t index_format, uint32_t stride) {
  FlushIndexedVertices();
  const uint8_t* dev = Guest(device);
  uint32_t vertices = be32(dev + d3d::kDevUpVertices), indices = be32(dev + d3d::kDevUpIndices);
  DrawCommand* d = RecordDraw(device, true, primitive, base_vertex, 0, index_count, /*is_inline=*/true);
  if (!d || !vertices || !indices) return;
  d->index32 = (index_format & 4) != 0;
  d->streams[0] = {0, vertex_count * stride, 0, stride, 2};
  g_up_draw = int64_t(g_packet.draws.size() - 1);
  g_up_vertices = vertices;
  g_up_vertex_bytes = vertex_count * stride;
  g_up_indices = indices;
  g_up_index_bytes = index_count * (d->index32 ? 4 : 2);
}

void OnDrawIndexed(uint8_t*, uint32_t device, uint32_t primitive, uint32_t base_vertex, uint32_t start,
                   uint32_t count) {
  if (Probing()) ProbeDraw("drawidx", device);
  RecordDraw(device, true, primitive, int32_t(base_vertex), start, count);
}

void OnDraw(uint8_t*, uint32_t device, uint32_t primitive, uint32_t start, uint32_t count) {
  if (Probing()) ProbeDraw("draw", device);
  RecordDraw(device, false, primitive, 0, start, count);
}

// Diagnostic: which shadowed registers the D3D runtime changes inside its draw calls (state it
// flushes lazily there; a snapshot taken before the call misses it).
std::vector<uint8_t> g_probe_pre;
std::unordered_map<uint32_t, uint32_t> g_probe_changes;
uint32_t g_probe_draws = 0, g_probe_reports = 0;

void ProbeDrawBefore(uint32_t device) {
  if (g_probe_reports >= 6) return;
  const uint8_t* shadow = Guest(device) + kRegShadowBegin;
  g_probe_pre.assign(shadow, shadow + kRegShadowSize);
}

void ProbeDrawAfter(uint32_t device) {
  if (g_probe_reports >= 6 || g_probe_pre.size() != kRegShadowSize) return;
  const uint8_t* shadow = Guest(device) + kRegShadowBegin;
  for (const auto& b : xenos_regs::kBlocks)
    for (uint32_t i = 0; i < b.count; i++) {
      uint32_t off = b.device_offset - kRegShadowBegin + 4 * i;
      if (off + 4 <= kRegShadowSize && std::memcmp(shadow + off, g_probe_pre.data() + off, 4) != 0)
        g_probe_changes[b.first_reg + i]++;
    }
  if (++g_probe_draws % 2000 == 0) {
    g_probe_reports++;
    std::vector<std::pair<uint32_t, uint32_t>> v(g_probe_changes.begin(), g_probe_changes.end());
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second > b.second; });
    std::string line;
    for (size_t k = 0; k < std::min<size_t>(v.size(), 16); k++) line += fmt::format(" {:04X}x{}", v[k].first, v[k].second);
    REXLOG_INFO("[native] registers changed inside D3D draw calls (per 2000 draws):{}", line);
    g_probe_changes.clear();
  }
}

thread_local uint32_t g_clear_surface_before = 0, g_clear_depth_before = 0;
uint32_t g_clear_logged = 0;

void OnClearBegin(uint32_t device) {
  FlushIndexedVertices();
  const uint8_t* shadow = Guest(device) + kRegShadowBegin;
  g_clear_surface_before = xenos_regs::Read(shadow, xenos_regs::RB_SURFACE_INFO);
  g_clear_depth_before = xenos_regs::Read(shadow, xenos_regs::RB_DEPTH_INFO);
}

void OnClear(uint32_t device, uint32_t flags, uint32_t color, float z, uint32_t stencil, uint32_t rect_count,
             uint32_t rects) {
  if (!Active()) return;
  {
    const uint8_t* shadow = Guest(device) + kRegShadowBegin;
    uint32_t surface = xenos_regs::Read(shadow, xenos_regs::RB_SURFACE_INFO);
    uint32_t depth = xenos_regs::Read(shadow, xenos_regs::RB_DEPTH_INFO);
    if ((surface != g_clear_surface_before || depth != g_clear_depth_before) && g_clear_logged < 40) {
      g_clear_logged++;
      REXLOG_INFO("[native] clear flags {:X}: surface info {:08X} -> {:08X}, depth info {:08X} -> {:08X} across D3D Clear",
                  flags, g_clear_surface_before, surface, g_clear_depth_before, depth);
    }
  }
  ClearCommand c{flags, color, stencil, z, g_packet.Push(Guest(device) + kRegShadowBegin, kRegShadowSize)};
  if (rect_count && rects) {
    // More rects than fit: clear their bounding box.
    const uint8_t* p = Guest(rects);
    c.rect_count = std::min(rect_count, ClearCommand::kMaxRects);
    for (uint32_t i = 0; i < rect_count; i++) {
      uint32_t slot = std::min(i, ClearCommand::kMaxRects - 1);
      for (int k = 0; k < 4; k++) {
        int32_t v = int32_t(be32(p + 16 * i + 4 * k));
        c.rects[slot][k] = i < ClearCommand::kMaxRects ? v
                           : k < 2 ? std::min(c.rects[slot][k], v) : std::max(c.rects[slot][k], v);
      }
    }
  }
  g_packet.commands.push_back({CommandKind::kClear, uint32_t(g_packet.clears.size()), WritePointer(device)});
  NoteCaptured(g_packet.commands.back());
  g_packet.clears.push_back(c);
}

void OnResolve(uint32_t device, uint32_t flags, uint32_t rect, uint32_t dest_texture, uint32_t dest_point,
               uint32_t clear_color, float clear_z, uint32_t level, uint32_t face) {
  FlushIndexedVertices();
  if (!Active()) return;
  ResolveCommand r;
  r.flags = flags;
  r.dest_texture = dest_texture;
  r.dest_level = level;
  r.dest_face = face;
  r.regs = g_packet.Push(Guest(device) + kRegShadowBegin, kRegShadowSize);
  if (rect) {
    const uint8_t* p = Guest(rect);
    for (int i = 0; i < 4; i++) r.source_rect[i] = be32(p + 4 * i);
    r.has_rect = true;
  }
  r.clear_z = clear_z;
  if (clear_color) {
    const uint8_t* p = Guest(clear_color);
    for (int i = 0; i < 4; i++) {
      uint32_t v = be32(p + 4 * i);
      std::memcpy(&r.clear_color[i], &v, 4);
    }
  }
  if (dest_point) {
    const uint8_t* p = Guest(dest_point);
    r.dest_point[0] = be32(p);
    r.dest_point[1] = be32(p + 4);
    r.has_point = true;
  }
  if (dest_texture) {
    const uint8_t* t = Guest(dest_texture);
    for (int i = 0; i < 13; i++) r.dest_words[i] = be32(t + 4 * i);
    // The texture object stores a virtual base address; the fetch constants the GPU samples with
    // carry the physical one (the 0xE0000000 range maps with a 0x1000 offset). Use the physical
    // address so resolves and later texture fetches agree.
    uint32_t& dword1 = r.dest_words[8];
    uint32_t physical = REX_KERNEL_MEMORY()->GetPhysicalAddress(dword1 & 0xFFFFF000);
    if (physical != UINT32_MAX) dword1 = (dword1 & 0xFFF) | (physical & 0xFFFFF000);
  }
  g_packet.commands.push_back({CommandKind::kResolve, uint32_t(g_packet.resolves.size()), WritePointer(device)});
  NoteCaptured(g_packet.commands.back());
  g_packet.resolves.push_back(r);
}

// D3D occlusion queries. With --mgsv_native=on the command processor only fakes them (every query
// passes 1000 samples, so lens flares shine through walls); the native renderer counts the samples
// for real and GetData returns that count instead (OverrideQueryResult).
namespace {

struct QueryState {
  uint32_t issued = 0, done = 0;  // serial of the last END, and of the last published result
  uint32_t samples = 0;
  uint64_t issue_frame = 0;
  bool sun = false;  // its bracket held the sun disc's draw (MGSV_SUN_QUERY_LOG)
};
std::mutex g_query_mutex;
std::unordered_map<uint32_t, QueryState> g_queries;
struct QueryStats {
  uint32_t issued = 0, native = 0, stale = 0, pending = 0, fallback = 0;
} g_query_stats;

}  // namespace

void OnQueryIssue(uint32_t query, uint32_t flags) {
  FlushIndexedVertices();
  if (!Active() || !query) return;
  const uint8_t* q = Guest(query);
  constexpr uint32_t kOcclusion = 9;  // D3DQUERYTYPE_OCCLUSION
  if (be32(q + 4) != kOcclusion) return;
  uint32_t device = be32(q);
  QueryCommand c{query, 0, (flags & 2) != 0};  // D3DISSUE_BEGIN = 2, D3DISSUE_END = 1
  if (!c.begin) {
    if (!(flags & 1)) return;
    std::lock_guard lock(g_query_mutex);
    QueryState& st = g_queries[query];
    // MGSV_SUN_QUERY_LOG=1 (diagnostic): mark the query whose bracket holds the sun disc (vs 1454EF27).
    static const bool sun_log = std::getenv("MGSV_SUN_QUERY_LOG") != nullptr;
    if (sun_log)
      for (auto it = g_packet.commands.rbegin(); it != g_packet.commands.rend(); ++it) {
        if (it->kind == CommandKind::kQuery) break;
        if (it->kind == CommandKind::kDraw && g_packet.draws[it->index].vs_hash == 0x1454EF27092E5C24ull) {
          st.sun = true;
          break;
        }
      }
    c.serial = ++st.issued;
    st.issue_frame = g_frame.load(std::memory_order_relaxed);
    g_query_stats.issued++;
  }
  g_packet.commands.push_back({CommandKind::kQuery, uint32_t(g_packet.queries.size()), WritePointer(device)});
  NoteCaptured(g_packet.commands.back());
  g_packet.queries.push_back(c);
}

void PublishQueryResult(uint32_t query, uint32_t serial, uint64_t samples) {
  std::lock_guard lock(g_query_mutex);
  auto it = g_queries.find(query);
  if (it == g_queries.end() || serial < it->second.done) return;
  it->second.done = serial;
  if (it->second.sun)
    REXLOG_INFO("[sunq] query {:08X} #{} {} samples, guest frame {}", query, serial, samples,
                g_frame.load(std::memory_order_relaxed));
  // MGSV_QUERY_TRANSITIONS=1 (diagnostic): results that turn zero or non-zero, with the frame.
  static const bool log_t = std::getenv("MGSV_QUERY_TRANSITIONS") != nullptr;
  if (log_t && (it->second.samples == 0) != (samples == 0))
    REXLOG_INFO("[native] query {:08X} #{} -> {} samples (was {}), guest frame {}", query, serial, samples,
                it->second.samples, g_frame.load(std::memory_order_relaxed));
  it->second.samples = uint32_t(std::min<uint64_t>(samples, UINT32_MAX));
  // MGSV_QUERY_LOG=1 (diagnostic): every 30th result; MGSV_QUERY_FORCE=N: report N samples.
  static const bool log_q = std::getenv("MGSV_QUERY_LOG") != nullptr;
  static const char* force_q = std::getenv("MGSV_QUERY_FORCE");
  if (log_q && serial % 30 == 0) REXLOG_INFO("[native] query {:08X} #{}: {} samples", query, serial, samples);
  if (force_q) it->second.samples = uint32_t(std::strtoul(force_q, nullptr, 10));
}

QueryOverride OverrideQueryResult(uint32_t query, uint32_t* samples) {
  std::lock_guard lock(g_query_mutex);
  auto it = g_queries.find(query);
  if (it == g_queries.end() || !it->second.issued) return QueryOverride::kOriginal;
  QueryState& st = it->second;
  if (st.done == st.issued) {
    *samples = st.samples;
    g_query_stats.native++;
    return QueryOverride::kReady;
  }
  // another title re-issues its corona queries every few frames, sooner than the native renderer (two to
  // three frames behind, results after the GPU fence) answers them: waiting for the latest left
  // ~96% of polls "not ready" and flares froze. The newest finished result is a few frames old.
  if (st.done) {
    *samples = st.samples;
    g_query_stats.stale++;
    return QueryOverride::kReady;
  }
  // The native frame holding it may never render (dropped, or the END sat in an unrun command
  // buffer): after a few frames the command processor's answer stands.
  constexpr uint64_t kPatienceFrames = 8;
  if (g_frame.load(std::memory_order_relaxed) - st.issue_frame > kPatienceFrames) {
    g_query_stats.fallback++;
    return QueryOverride::kOriginal;
  }
  g_query_stats.pending++;
  return QueryOverride::kNotReady;
}

// D3D command buffers. another title records some draws (outdoor scenery) into command buffers and runs
// them later, possibly every frame: the draw hooks fire while recording (their PM4 goes into the
// buffer), nothing fires when the GPU executes them. Commands captured with a write pointer inside
// a buffer that 82E22700 runs are moved out of the frame into that buffer's recording and appended
// to the frame at every run, like the GPU executes them.
namespace {

struct RecordedBuffer {
  uint32_t begin = 0, end = 0;  // guest physical PM4 range
  FramePacket packet;
};
std::vector<RecordedBuffer> g_buffers;
struct BufferStats {
  uint32_t runs = 0, replayed = 0, recorded = 0, empty = 0, frames = 0;
} g_buffer_stats;

void CopyCommand(FramePacket& dst, const FramePacket& src, const Command& c, uint32_t pm4) {
  auto blob = [&](uint32_t at, uint32_t size) { return size ? dst.Push(src.At(at), size) : 0u; };
  switch (c.kind) {
    case CommandKind::kDraw: {
      DrawCommand d = src.draws[c.index];
      d.regs = blob(d.regs, kRegShadowSize);
      d.fetch = blob(d.fetch, kFetchSize);
      d.vs_consts = blob(d.vs_consts, kAluSize);
      d.ps_consts = blob(d.ps_consts, kAluSize);
      if (d.inline_size) d.inline_vertices = blob(d.inline_vertices, d.inline_size);
      if (d.inline_index_size) d.inline_indices = blob(d.inline_indices, d.inline_index_size);
      dst.commands.push_back({c.kind, uint32_t(dst.draws.size()), pm4});
      dst.draws.push_back(d);
      break;
    }
    case CommandKind::kClear: {
      ClearCommand k = src.clears[c.index];
      k.regs = blob(k.regs, kRegShadowSize);
      dst.commands.push_back({c.kind, uint32_t(dst.clears.size()), pm4});
      dst.clears.push_back(k);
      break;
    }
    case CommandKind::kQuery: {
      dst.commands.push_back({c.kind, uint32_t(dst.queries.size()), pm4});
      dst.queries.push_back(src.queries[c.index]);
      break;
    }
    case CommandKind::kResolve: {
      ResolveCommand k = src.resolves[c.index];
      k.regs = blob(k.regs, kRegShadowSize);
      dst.commands.push_back({c.kind, uint32_t(dst.resolves.size()), pm4});
      dst.resolves.push_back(k);
      break;
    }
  }
}

// Moves the frame's commands written into [begin, end) into `out` (replacing what it held).
// Returns how many moved; the per-kind vectors keep the moved entries, only commands is rebuilt.
uint32_t TakeRecorded(uint32_t begin, uint32_t end, FramePacket& out) {
  uint32_t moved = 0;
  for (const auto& c : g_packet.commands)
    if (c.pm4 >= begin && c.pm4 < end) moved++;
  if (!moved) return 0;
  out.Clear();
  std::vector<Command> keep;
  keep.reserve(g_packet.commands.size() - moved);
  for (const auto& c : g_packet.commands) {
    if (c.pm4 >= begin && c.pm4 < end) CopyCommand(out, g_packet, c, c.pm4);
    else keep.push_back(c);
  }
  g_packet.commands.swap(keep);
  return moved;
}

RecordedBuffer& BufferFor(uint32_t begin, uint32_t end) {
  for (auto& b : g_buffers)
    if (b.begin == begin) {
      b.end = std::max(b.end, end);
      return b;
    }
  if (g_buffers.size() < 24)
    REXLOG_INFO("[native] command buffer {:08X}-{:08X} ({} bytes) runs for the first time", begin, end, end - begin);
  g_buffers.push_back({begin, end, {}});
  return g_buffers.back();
}

}  // namespace

void OnCommandBufferRun(uint32_t device, uint32_t write_before, uint32_t write_after) {
  FlushIndexedVertices();
  {  // MGSV diagnostic
    static std::atomic<uint32_t> logged{0};
    if (logged.fetch_add(1) < 16) {
      std::string words;
      if (write_before && write_after > write_before && write_after - write_before <= 64)
        for (uint32_t at = 0; at < write_after - write_before; at += 4)
          words += fmt::format(" {:08X}", be32(Guest(write_before) + at));
      REXLOG_INFO("[native-probe] command buffer run: device {:08X} write {:08X} -> {:08X}:{}", device, write_before,
                  write_after, words);
    }
  }
  if (!Active() || !write_before || write_after <= write_before || write_after - write_before > 4096) return;
  const uint8_t* p = Guest(write_before);
  for (uint32_t at = 0; at + 12 <= write_after - write_before; at += 4) {
    if (be32(p + at) != 0xC0013F00) continue;  // PM4 type 3 INDIRECT_BUFFER, 2 dwords
    uint32_t begin = be32(p + at + 4), dwords = be32(p + at + 8) & 0xFFFFF;
    uint32_t end = begin + dwords * 4;
    g_buffer_stats.runs++;
    RecordedBuffer& b = BufferFor(begin, end);
    g_buffer_stats.recorded += TakeRecorded(begin, end, b.packet);
    if (b.packet.commands.empty()) g_buffer_stats.empty++;
    for (const auto& c : b.packet.commands) CopyCommand(g_packet, b.packet, c, 0);
    g_buffer_stats.replayed += uint32_t(b.packet.commands.size());
    at += 8;
  }
}

// MGSV: Direct3D launches command segments (its own and Fox's worker-recorded buffers) through
// 82E2F6B0(device, {size dwords | flags << 24, address}[count]): the draws recorded into each range
// run here, in this order.
// Run lists launched this frame (guest virtual address, dwords) and where in the main command
// order they execute. Direct3D launches a run list before it is filled (the GPU waits on
// WAIT_REG_MEM until Fox's workers finish; 82E347A0 then writes one INDIRECT_BUFFER per recorded
// segment), so their worker commands are placed at Swap (PlaceWorkerCommands).
struct Launch { uint32_t address, dwords; size_t insert_at; };
std::vector<Launch> g_launches;

void OnSegmentsRun(uint32_t device, uint32_t descriptors, uint32_t count) {
  g_cur = &g_main_packet;
  FlushIndexedVertices();
  if (!Active() || !descriptors || !count || count > 4096) return;
  for (uint32_t i = 0; i < count; i++) {
    const uint8_t* desc = Guest(descriptors + 8 * i);
    const uint32_t size = be32(desc) & 0xFFFFFF, address = be32(desc + 4);
    if (address && size && size <= 4096) g_launches.push_back({address, size, g_main_packet.commands.size()});
  }
}

void PlaceWorkerCommands(FramePacket& dst, std::vector<Launch>& launches) {
  uint32_t placed = 0, lists = 0;
  {
    static std::atomic<uint32_t> dbg{0};
    if (g_frame.load() > 1500 && dbg.fetch_add(1) < 3) {
      std::string text;
      for (const auto& l : launches) {
        const uint32_t phys = GuestPhysical(l.address);
        text += fmt::format(" {:08X}/{}@{}", phys, l.dwords, l.insert_at);
        if ((phys & 0x1FF00000) == 0x1D800000) {
          text += "[";
          for (uint32_t k = 0; k < std::min<uint32_t>(l.dwords, 8); k++) text += fmt::format(" {:08X}", be32(Guest(l.address) + 4 * k));
          text += "]";
        }
      }
      REXLOG_INFO("[native-probe] swap: {} launches, {} worker commands:{}", launches.size(),
                  g_worker_packet.commands.size(), text);
    }
  }
  for (auto l = launches.rbegin(); l != launches.rend() && !g_worker_packet.commands.empty(); ++l) {
    const uint8_t* p = Guest(l->address);
    std::vector<std::pair<uint32_t, uint32_t>> targets;
    for (uint32_t at = 0; at + 12 <= l->dwords * 4; at += 4)
      if ((be32(p + at) & 0xFFFFFFFE) == 0xC0013F00) {
        const uint32_t b = be32(p + at + 4) & 0x1FFFFFFF;
        targets.push_back({b, b + (be32(p + at + 8) & 0xFFFFF) * 4});
        at += 8;
      }
    if (targets.empty()) continue;
    const size_t tail = dst.commands.size();
    std::vector<bool> taken(g_worker_packet.commands.size(), false);
    for (const auto& [b, e] : targets)  // (a list replayed per tile names a block twice: first wins)
      for (size_t k = 0; k < g_worker_packet.commands.size(); k++) {
        const auto& c = g_worker_packet.commands[k];
        if (!taken[k] && c.pm4 >= b && c.pm4 < e) {
          CopyCommand(dst, g_worker_packet, c, 0);
          taken[k] = true;
        }
      }
    const size_t added = dst.commands.size() - tail;
    if (!added) continue;
    std::rotate(dst.commands.begin() + std::min(l->insert_at, tail), dst.commands.begin() + tail,
                dst.commands.end());
    std::vector<Command> keep;
    for (size_t k = 0; k < g_worker_packet.commands.size(); k++)
      if (!taken[k]) keep.push_back(g_worker_packet.commands[k]);
    g_worker_packet.commands.swap(keep);
    placed += uint32_t(added), lists++;
  }
  launches.clear();
  static std::atomic<uint32_t> logged{0};
  if (placed && logged.fetch_add(1) < 6)
    REXLOG_INFO("[native] placed {} worker commands from {} run lists; {} left", placed, lists,
                g_worker_packet.commands.size());
  if (g_worker_packet.commands.empty()) {
    g_worker_packet.Clear();
    g_worker_frames = 0;
  }
}

// MGSV: Direct3D's predicated-tiling end (82E3D8C0, device r4) writes INDIRECT_BUFFER packets that
// launch Fox's worker command blocks: the worker commands recorded into them execute here.
void OnWorkerBlocksLaunched(uint32_t device, uint32_t write_before, uint32_t write_after) {
  g_cur = &g_main_packet;
  FlushIndexedVertices();
  if (!Active() || !write_before || write_after <= write_before || write_after - write_before > 4096 ||
      g_worker_packet.commands.empty())
    return;
  const uint8_t* p = Guest(write_before);
  for (uint32_t at = 0; at + 12 <= write_after - write_before; at += 4) {
    if (be32(p + at) != 0xC0013F00) continue;  // PM4 type 3 INDIRECT_BUFFER, 2 dwords
    const uint32_t begin = be32(p + at + 4) & 0x1FFFFFFF, end = begin + (be32(p + at + 8) & 0xFFFFF) * 4;
    std::vector<Command> keep;
    keep.reserve(g_worker_packet.commands.size());
    uint32_t moved = 0;
    for (const auto& c : g_worker_packet.commands) {
      if (c.pm4 >= begin && c.pm4 < end) {
        CopyCommand(g_main_packet, g_worker_packet, c, 0);
        moved++;
      } else {
        keep.push_back(c);
      }
    }
    g_worker_packet.commands.swap(keep);
    g_buffer_stats.runs++;
    g_buffer_stats.replayed += moved;
    static std::atomic<uint32_t> logged{0};
    if (logged.fetch_add(1) < 6)
      REXLOG_INFO("[native] worker block {:08X}-{:08X} launched: {} commands", begin, end, moved);
    at += 8;
  }
  if (g_worker_packet.commands.empty()) {
    g_worker_packet.Clear();
    g_worker_frames = 0;
  }
}

// The frame in ring order; commands past `swap_pos` (worker commands already recorded for the next
// frame) move to `carry`.
void OrderFrame(uint32_t swap_pos, FramePacket& carry) {
  if (!g_ring_size.load()) return;
  const uint32_t swap_dist = RingDist(swap_pos);
  std::vector<Command> now, later;
  now.reserve(g_main_packet.commands.size());
  for (auto& c : g_main_packet.commands) {
    if (!c.ring_pos) c.ring_pos = swap_pos;  // its segment is launched by the Swap
    (RingDist(c.ring_pos) <= swap_dist ? now : later).push_back(c);
  }
  std::stable_sort(now.begin(), now.end(), [](const Command& a, const Command& b) {
    const uint32_t da = RingDist(a.ring_pos), db = RingDist(b.ring_pos);
    return da != db ? da < db : a.serial < b.serial;
  });
  for (const auto& c : later) {
    CopyCommand(carry, g_main_packet, c, c.pm4);
    carry.commands.back().ring_pos = c.ring_pos;
    carry.commands.back().serial = c.serial;
  }
  g_main_packet.commands.swap(now);
  static std::atomic<uint32_t> logged{0};
  if (logged.fetch_add(1) < 5)
    REXLOG_INFO("[native] frame ordered by ring position: {} commands, {} carried to the next frame",
                g_main_packet.commands.size(), later.size());
}

// Direct3D's draw-time shader constant loads (82E44008: LOAD_ALU_CONSTANT packets, emitted inside
// the draw call after its constants were captured): `dwords` dwords from guest memory at `source`
// into the constant file at dword `dest` (0-1023 vertex, 1024-2047 pixel). Applied to the draw this
// thread just captured, on a copy of its constant block.
void OnConstantLoad(uint32_t dest, uint32_t dwords, uint32_t source) {
  FramePacket* p = g_last_draw_packet;
  if (!p || g_last_draw < 0 || size_t(g_last_draw) >= p->draws.size() || !dwords || dest + dwords > 2048) return;
  DrawCommand& d = p->draws[size_t(g_last_draw)];
  const uint8_t* src = Guest(source);
  for (int bank = 0; bank < 2; bank++) {
    const uint32_t lo = std::max<uint32_t>(dest, bank * 1024), hi = std::min<uint32_t>(dest + dwords, bank * 1024 + 1024);
    if (lo >= hi) continue;
    uint32_t& field = bank ? d.ps_consts : d.vs_consts;
    const uint32_t old = field;
    const uint32_t at = uint32_t(p->arena.size());
    uint8_t* copy = p->arena.Grow(kAluSize);
    if (old) std::memcpy(copy, p->arena.data() + old, kAluSize);
    else std::memset(copy, 0, kAluSize);
    std::memcpy(copy + 4 * (lo - bank * 1024), src + 4 * (lo - dest), 4 * (hi - lo));
    field = at;
  }
  static std::atomic<uint32_t> loads{0};
  if (loads.fetch_add(1) < 4)
    REXLOG_INFO("[native] draw-time constant load: {} dwords to c{} (dword {})", dwords, (dest % 1024) / 4, dest);
}

void OnCaptureSwap(uint32_t device, uint32_t front_buffer) {
  FlushIndexedVertices();
  g_cur = &g_main_packet;
  // Worker commands that never ran (a buffer the game dropped): cleared after a few frames so the
  // pending packet does not grow.
  if (!g_worker_packet.commands.empty() && ++g_worker_frames > 4) {
    static std::atomic<uint32_t> logged{0};
    if (logged.fetch_add(1) < 10)
      REXLOG_WARN("[native] {} worker commands never ran; dropped (pm4 {:08X} {:08X} {:08X} .. {:08X})",
                  g_worker_packet.commands.size(), g_worker_packet.commands[0].pm4,
                  g_worker_packet.commands[std::min<size_t>(1, g_worker_packet.commands.size() - 1)].pm4,
                  g_worker_packet.commands[std::min<size_t>(2, g_worker_packet.commands.size() - 1)].pm4,
                  g_worker_packet.commands.back().pm4);
    if (logged.load() <= 3) {  // what the worker commands are
      std::map<std::pair<int, uint64_t>, uint32_t> kinds;
      for (const auto& c : g_worker_packet.commands)
        kinds[{int(c.kind), c.kind == CommandKind::kDraw ? g_worker_packet.draws[c.index].vs_hash : 0}]++;
      for (const auto& [k, n] : kinds)
        REXLOG_INFO("[native-probe] worker command kind {} vs {:016X}: {}", k.first, k.second, n);
    }
    g_worker_packet.Clear();
    g_worker_frames = 0;
  }
  // Commands recorded this frame into known buffers that did not run yet: they run later.
  for (auto& b : g_buffers) {
    FramePacket fresh;
    if (TakeRecorded(b.begin, b.end, fresh)) {
      g_buffer_stats.recorded += uint32_t(fresh.commands.size());
      b.packet = std::move(fresh);
    }
  }
  if (g_buffer_stats.frames % 300 == 299 && g_query_stats.issued) {
    std::lock_guard lock(g_query_mutex);
    REXLOG_INFO("[native] occlusion queries per 300 frames: {} issued, results {} native, {} a few frames old, "
                "{} not ready yet, {} fell back to the command processor ({} query objects)",
                g_query_stats.issued, g_query_stats.native, g_query_stats.stale, g_query_stats.pending,
                g_query_stats.fallback, g_queries.size());
    g_query_stats = {};
  }
  if (g_buffer_stats.frames % 300 == 299) {
    auto kb = [](uint64_t b) { return b / 300 / 1024; };
    REXLOG_INFO("[native] capture constants per frame (KB compared / copied): fetch {}/{} vs {}/{} ps {}/{}",
                kb(g_copy_bytes[0][0]), kb(g_copy_bytes[0][1]), kb(g_copy_bytes[1][0]), kb(g_copy_bytes[1][1]),
                kb(g_copy_bytes[2][0]), kb(g_copy_bytes[2][1]));
    std::memset(g_copy_bytes, 0, sizeof(g_copy_bytes));
  }
  if (++g_buffer_stats.frames % 300 == 0 && g_buffer_stats.runs) {
    REXLOG_INFO("[native] command buffers: {} known, per 300 frames {} runs ({} with nothing recorded), "
                "{} commands replayed, {} recorded",
                g_buffers.size(), g_buffer_stats.runs, g_buffer_stats.empty, g_buffer_stats.replayed,
                g_buffer_stats.recorded);
    g_buffer_stats = {0, 0, 0, 0, g_buffer_stats.frames};
  }
  uint64_t frame = g_frame.fetch_add(1, std::memory_order_relaxed);
  draw_guard::BeginFrame(frame + 1);
  if (g_collapse.frame_bad || g_collapse.frame_good) {
    g_collapse.streak = g_collapse.frame_bad && !g_collapse.frame_good ? g_collapse.streak + 1 : 0;
    if (g_collapse.streak == 120 && !g_collapse.requested) {
      g_collapse.requested = true;
      REXLOG_INFO("[native] tree leaf draws collapsed (c232.z = 0) for 120 frames at guest frame {}: requesting a "
                  "frame dump", frame);
      std::ofstream(LogPath("dump_request")) << "collapse\n";
    }
    g_collapse.frame_bad = g_collapse.frame_good = false;
  }
  if (!Active()) return;
  g_packet.index = frame;
  g_packet.front_buffer = front_buffer;
  if (REXCVAR_GET(mgsv_native) == "on") NoteGuestSwap(frame);
  {
    static size_t max_bytes = 0, max_draws = 0, max_inline = 0;
    max_bytes = std::max(max_bytes, g_packet.arena.size());
    max_draws = std::max(max_draws, g_packet.draws.size());
    if (frame % 300 == 0) {
      REXLOG_INFO("[native] packets per 300 frames: largest {} KB, most draws {}", max_bytes >> 10, max_draws);
      max_bytes = max_draws = 0;
    }
  }
  FramePacket carry;
  const uint32_t swap_pos = device ? GuestPhysical(be32(Guest(device) + 11088)) : 0;
  (void)swap_pos;  // (ring-position ordering replaced by OrderByExecution)
  Submit(std::move(g_packet));
  g_packet = TakeSpare();
  g_launches.clear();
  for (const auto& c : carry.commands) {
    CopyCommand(g_packet, carry, c, c.pm4);
    g_packet.commands.back().ring_pos = c.ring_pos;
    g_packet.commands.back().serial = c.serial;
  }
  if (swap_pos) g_frame_ring_start = swap_pos;
}

uint64_t GuestFrame() { return g_frame.load(std::memory_order_relaxed); }

}  // namespace mgsv::native

#define MGSV_HOOK_EXPORT __attribute__((visibility("default")))  // exported by the link options
// Called by the SDK's command processor (gpu_skip_rendering) before every EVENT_WRITE_SHD; returns
// the value to write. The game's fence (value N at every kick, sub_82E2FB90) is held back by
// --mgsv_native_fence_lag kicks: the real GPU runs about a frame behind the CPU, and the game
// fills some vertex buffers after the kick that carries their draw; this command processor runs
// right behind the CPU, so a copy at the real fence caught them half-filled (foliage flicker).
// Held-back values are released once the command processor idles (the game waits for them) and
// at every swap.
namespace mgsv::native {
static std::mutex g_fence_mutex;
static uint32_t g_fence_latest = 0, g_fence_written = 0, g_fence_endian = 0;
static bool g_fence_any = false;

static void StoreFence(uint32_t address, uint32_t value, uint32_t endian) {
  switch (endian) {  // xenos::GpuSwap, then the command processor's host-order store
    case 1: value = ((value & 0x00FF00FFu) << 8) | ((value >> 8) & 0x00FF00FFu); break;
    case 2: value = __builtin_bswap32(value); break;
    case 3: value = (value << 16) | (value >> 16); break;
  }
  std::memcpy(REX_KERNEL_MEMORY()->TranslatePhysical(address), &value, 4);
}

// Releases every held-back fence (command processor thread: idle, or before its swap).
void FenceFlush() {
  std::lock_guard lock(g_fence_mutex);
  uint32_t address = g_fence_address.load(std::memory_order_relaxed);
  if (!g_fence_any || !address || g_fence_written == g_fence_latest) return;
  g_fence_written = g_fence_latest;
  FenceReached(g_fence_written);
  StoreFence(address & 0x1FFFFFFF, g_fence_written, g_fence_endian);
  mgsv::FenceWritten();
}
}  // namespace mgsv::native

#define MGSV_HOOK_EXPORT __attribute__((visibility("default")))  // exported by the link options
extern "C" MGSV_HOOK_EXPORT uint32_t rex_skip_rendering_fence(uint32_t address, uint32_t value, uint32_t endian) {
  using namespace mgsv::native;
  uint32_t fence = g_fence_address.load(std::memory_order_relaxed);
  if (!fence || (address & 0x1FFFFFFF) != (fence & 0x1FFFFFFF)) return value;
  std::lock_guard lock(g_fence_mutex);
  g_fence_latest = value;
  g_fence_endian = endian;
  uint32_t lag = uint32_t(std::max(0, REXCVAR_GET(mgsv_native_fence_lag))) * 2;  // the kick adds 2
  uint32_t target = value - lag;
  if (!g_fence_any || int32_t(target - g_fence_written) > 0) g_fence_written = target;
  g_fence_any = true;
  FenceReached(g_fence_written);
  // Stored here as well (the command processor stores the returned value again, on this same
  // thread), so that the threads sleeping in D3D's fence wait are woken after the value is there.
  StoreFence(address & 0x1FFFFFFF, g_fence_written, endian);
  mgsv::FenceWritten();
  return g_fence_written;
}

extern "C" MGSV_HOOK_EXPORT void rex_skip_rendering_idle() { mgsv::native::FenceFlush(); }

// MGSV: the order the GPU executes commands in. The SDK's command processor reports every indirect
// buffer it executes (rex_skip_rendering_ib) and each swap (PublishExecutedFrame, from
// rex_skip_rendering_swap); the render thread sorts a frame's commands by the first executed
// buffer holding them (OrderByExecution). Fox records draws on worker threads into command blocks
// that Direct3D launches later (twice: predicated tiling), so capture order is not GPU order.
namespace mgsv::native {
namespace {
std::mutex g_ib_mutex;
std::condition_variable g_ib_cv;
std::vector<std::pair<uint32_t, uint32_t>> g_ib_current;
std::map<uint64_t, std::vector<std::pair<uint32_t, uint32_t>>> g_ib_frames;
// The GPU's render-target / EDRAM / window / viewport registers as each executed buffer starts
// (what Fox's worker command blocks inherit), parallel to the buffer lists.
constexpr uint32_t kInheritRegs[] = {0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008,
                                     0x2009, 0x200A, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2010, 0x2081,
                                     0x2082, 0x210F, 0x2110, 0x2111, 0x2112, 0x2113, 0x2114, 0x2208};
using InheritState = std::array<uint32_t, std::size(kInheritRegs)>;
std::vector<InheritState> g_ib_state_current;
std::map<uint64_t, std::vector<InheritState>> g_ib_state_frames;
// Each executed draw packet's address and the GPU's state at it (first execution), per frame.
std::vector<std::pair<uint32_t, InheritState>> g_draw_state_current;
// Experiment: the GPU's ALU constants (VS 0x4000, PS 0x4400; 256 float4 each) at draws in Fox's
// worker command blocks, which inherit what they do not set themselves.
using AluConsts = std::array<uint32_t, 2048>;
std::vector<std::pair<uint32_t, uint64_t>> g_draw_ps_current;  // draw packet address, pixel shader ucode hash
std::vector<std::pair<uint32_t, uint64_t>> g_draw_vs_current;  // draw packet address, vertex shader ucode hash
std::map<uint64_t, std::vector<std::pair<uint32_t, uint64_t>>> g_draw_vs_frames;
std::vector<std::pair<uint32_t, uint32_t>> g_draw_info_current;  // draw packet, primitive << 24 | count
std::map<uint64_t, std::vector<std::pair<uint32_t, uint32_t>>> g_draw_info_frames;
std::unordered_map<uint64_t, std::vector<uint32_t>> g_vs_ucode;  // GPU vertex shader microcode by hash
std::map<uint64_t, std::vector<std::pair<uint32_t, uint64_t>>> g_draw_ps_frames;
std::vector<std::pair<uint32_t, std::shared_ptr<AluConsts>>> g_draw_consts_current;
std::map<uint64_t, std::vector<std::pair<uint32_t, std::shared_ptr<AluConsts>>>> g_draw_consts_frames;
std::map<uint64_t, std::vector<std::pair<uint32_t, InheritState>>> g_draw_state_frames;
// MGSV: Fox skins its characters on the GPU (memexport) into buffers it then draws from. The
// command processor runs those memexport draws ahead of the renderer, so by the time a frame is
// recorded the next frame's skinning may have overwritten the buffer (Snake's face tore into
// wedges as he moved). Each memexport write is copied when the command processor next draws,
// and a draw reading such a buffer keeps that copy (keyed by its packet address).
// MGSV: successive skinning draws export overlapping multi-MB rings. Share only
// byte-identical pages. Draws own immutable versions, the lookup never owns data.
constexpr uint32_t kExportPage = 4096;
struct ExportPage {
  uint32_t begin, end;
  uint8_t data[kExportPage];
};
using ExportPages = std::vector<std::shared_ptr<const ExportPage>>;
static std::shared_ptr<const ExportPages> SnapshotExport(uint32_t base, const uint8_t* src, uint32_t size) {
  // Accessed under g_ib_mutex. Separate page/control allocations let weak entries release page storage.
  static std::array<std::weak_ptr<const ExportPage>, (1u << 29) / kExportPage> latest;
  auto pages = std::make_shared<ExportPages>();
  pages->reserve((base % kExportPage + size + kExportPage - 1) / kExportPage);
  while (size) {
    const uint32_t lo = base % kExportPage, n = std::min(kExportPage - lo, size);
    auto& slot = latest[base / kExportPage];
    auto page = slot.lock();
    if (!page || lo < page->begin || lo + n > page->end || std::memcmp(page->data + lo, src, n)) {
      std::shared_ptr<ExportPage> fresh(new ExportPage);
      fresh->begin = lo;
      fresh->end = lo + n;
      std::memcpy(fresh->data + lo, src, n);
      slot = page = std::move(fresh);
    }
    pages->push_back(std::move(page));
    src += n;
    base += n;
    size -= n;
  }
  return pages;
}
// MGSV: the command processor batches memexport readbacks and lands them at the next point the
// CPU can look (a fence, the swap, idle): rex_memexport_queued tells draw order at queue time,
// rex_memexport_written fills the snapshot later, before the frame is handed to the renderer.
struct ExportHold {
  std::shared_ptr<const ExportPages> pages;  // null until written
};
struct MemexportCopy {
  uint32_t base = 0, size = 0;
  std::shared_ptr<ExportHold> hold;
  // MGSV: single-page reads need no temporary allocation.
  const uint8_t* Slice(uint32_t address, uint32_t bytes, std::vector<uint8_t>& scratch) const {
    if (!hold->pages) return nullptr;
    const ExportPages* pages = hold->pages.get();
    uint32_t i = address / kExportPage - base / kExportPage, start = address % kExportPage;
    if (bytes <= kExportPage - start) return (*pages)[i]->data + start;
    scratch.resize(bytes);
    for (uint32_t pos = 0; pos < bytes; ++i) {
      const uint32_t n = std::min(bytes - pos, kExportPage - start);
      std::memcpy(scratch.data() + pos, (*pages)[i]->data + start, n);
      pos += n;
      start = 0;
    }
    return scratch.data();
  }
  uint64_t swap = 0;  // g_ib_swaps when copied: copies not rewritten for 2 frames are dropped
};
uint64_t g_memexport_calls = 0;  // rex_memexport_written calls since the last swap (diagnostic)
struct DirtyExport {
  uint32_t base, size;
  std::shared_ptr<ExportHold> hold;
};
std::vector<DirtyExport> g_memexport_dirty;                    // written (or queued) since the last draw
std::deque<DirtyExport> g_memexport_queued;                    // queued, waiting for their bytes
std::vector<MemexportCopy> g_memexport_live;                   // latest copy of each range
std::vector<std::pair<uint32_t, std::vector<MemexportCopy>>> g_draw_memexport_current;
std::map<uint64_t, std::vector<std::pair<uint32_t, std::vector<MemexportCopy>>>> g_draw_memexport_frames;
uint64_t g_ib_swaps = 0;
uint64_t g_export_floor = 0;  // MGSV: packets already consumed or timed out cannot use late copies.
// Commands kept from earlier frames by PM4 address, for command buffers the game recorded once and
// replays without drawing again (render thread only).
FramePacket g_store;
struct Stored { uint32_t index; uint64_t stored_frame, used_frame; };
std::map<uint32_t, Stored> g_store_index;
}  // namespace

void PublishExecutedFrame() {
  std::lock_guard lock(g_ib_mutex);
  {
    static std::atomic<uint32_t> logged{0};
    if (logged.fetch_add(1) < 12)
      REXLOG_INFO("[native-probe] command processor swap {} at {} us ({} buffers)", g_ib_swaps,
                  std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() % 100000000,
                  g_ib_current.size());
  }
  g_ib_state_frames[g_ib_swaps] = std::move(g_ib_state_current);
  g_ib_state_current.clear();
  g_draw_state_frames[g_ib_swaps] = std::move(g_draw_state_current);
  g_draw_state_current.clear();
  g_draw_consts_frames[g_ib_swaps] = std::move(g_draw_consts_current);
  g_draw_consts_current.clear();
  g_draw_ps_frames[g_ib_swaps] = std::move(g_draw_ps_current);
  g_draw_ps_current.clear();
  g_draw_vs_frames[g_ib_swaps] = std::move(g_draw_vs_current);
  g_draw_vs_current.clear();
  g_draw_info_frames[g_ib_swaps] = std::move(g_draw_info_current);
  g_draw_info_current.clear();
  while (!g_draw_info_frames.empty() && g_draw_info_frames.begin()->first + 16 < g_ib_swaps)
    g_draw_info_frames.erase(g_draw_info_frames.begin());
  {  // MGSV diagnostic: where do skinning copies get lost? (every 300 swaps)
    static uint64_t pushes_logged = 0;
    if (g_ib_swaps % 300 == 0 && pushes_logged++ < 40)
      REXLOG_INFO("[memexport] swap {}: {} written calls, {} live copies, {} draws with copies this frame, floor {}",
                  g_ib_swaps, g_memexport_calls, g_memexport_live.size(), g_draw_memexport_current.size(), g_export_floor);
    g_memexport_calls = 0;
  }
  // MGSV: skip late packets but keep the live ranges for future draws.
  if (g_ib_swaps >= g_export_floor) g_draw_memexport_frames[g_ib_swaps] = std::move(g_draw_memexport_current);
  g_draw_memexport_current.clear();
  // Skinning outputs move around guest memory from frame to frame: without this the copies of
  // every range ever written were kept (4 GB of Malloc Large a minute into the intro cinematic).
  std::erase_if(g_memexport_live, [](const MemexportCopy& m) { return m.swap + 2 < g_ib_swaps; });
  while (!g_draw_memexport_frames.empty() && g_draw_memexport_frames.begin()->first + 8 < g_ib_swaps)
    g_draw_memexport_frames.erase(g_draw_memexport_frames.begin());
  while (!g_draw_vs_frames.empty() && g_draw_vs_frames.begin()->first + 16 < g_ib_swaps)
    g_draw_vs_frames.erase(g_draw_vs_frames.begin());
  while (!g_draw_ps_frames.empty() && g_draw_ps_frames.begin()->first + 16 < g_ib_swaps)
    g_draw_ps_frames.erase(g_draw_ps_frames.begin());
  while (!g_draw_consts_frames.empty() && g_draw_consts_frames.begin()->first + 6 < g_ib_swaps)
    g_draw_consts_frames.erase(g_draw_consts_frames.begin());
  while (!g_draw_state_frames.empty() && g_draw_state_frames.begin()->first + 16 < g_ib_swaps)
    g_draw_state_frames.erase(g_draw_state_frames.begin());
  g_ib_frames[g_ib_swaps++] = std::move(g_ib_current);
  g_ib_current.clear();
  while (!g_ib_state_frames.empty() && g_ib_state_frames.begin()->first + 16 < g_ib_swaps)
    g_ib_state_frames.erase(g_ib_state_frames.begin());
  while (!g_ib_frames.empty() && g_ib_frames.begin()->first + 16 < g_ib_swaps) g_ib_frames.erase(g_ib_frames.begin());
  g_ib_cv.notify_all();
}

// The GPU's state at the first executed draw packet at or after `pm4` (a draw's packets start
// where Direct3D's write pointer was when the draw was captured), within 16 KB.
// This frame's captured packet addresses, sorted (OrderByExecution). A GPU record found for a
// captured draw (the first draw packet at or after it) belongs to it only if it comes before the
// next captured command: a draw whose packets spill into the next segment would otherwise take
// the first record of an unrelated list.
thread_local std::vector<uint32_t> t_captured_pm4;
bool BeforeNextCaptured(uint32_t pm4, uint32_t found) {
  if (found < pm4 || found - pm4 > 16384) return false;
  auto next = std::upper_bound(t_captured_pm4.begin(), t_captured_pm4.end(), pm4);
  return next == t_captured_pm4.end() || found < *next;
}

// The address to look a command's GPU records up by: its matched packet when known.
inline uint32_t GpuKey(const Command& c) { return c.gpu == ~0u ? 0u : c.gpu ? c.gpu : c.pm4; }

const InheritState* DrawState(const std::vector<std::pair<uint32_t, InheritState>>& states, uint32_t pm4) {
  if (!pm4) return nullptr;
  auto it = std::lower_bound(states.begin(), states.end(), pm4,
                             [](const auto& e, uint32_t v) { return e.first < v; });
  if (it == states.end() || !BeforeNextCaptured(pm4, it->first)) return nullptr;
  return &it->second;
}

bool OrderByExecution(FramePacket& f) {
  std::vector<InheritState> ib_states;
  std::vector<std::pair<uint32_t, InheritState>> draw_states;
  std::vector<std::pair<uint32_t, std::shared_ptr<AluConsts>>> draw_consts;
  std::vector<std::pair<uint32_t, uint64_t>> draw_ps;
  std::vector<std::pair<uint32_t, uint64_t>> draw_vs;
  std::vector<std::pair<uint32_t, uint32_t>> draw_info;
  std::vector<std::pair<uint32_t, std::vector<MemexportCopy>>> draw_memexport;
  std::vector<uint8_t> export_scratch;  // MGSV: shared across all paged reads in this packet.
  {
    static std::atomic<uint32_t> logged{0};
    if (logged.fetch_add(1) < 12)
      REXLOG_INFO("[native-probe] renderer wants frame {} at {} us", f.index,
                  std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() % 100000000);
  }
  std::vector<std::pair<uint32_t, uint32_t>> ibs;
  {
    std::unique_lock lock(g_ib_mutex);
    // One short wait: a frame still without its list is held by the render loop (the previous image
    // stays up). Waiting longer stalled the game thread behind the renderer (frozen shots, audio gaps).
    g_ib_cv.wait_for(lock, std::chrono::milliseconds(200), [&] { return g_ib_frames.count(f.index) != 0; });
    // MGSV: OrderByExecution runs once in packet order, including on a timeout.
    g_export_floor = f.index + 1;
    if (g_ib_swaps < g_export_floor) g_draw_memexport_current.clear();
    g_draw_memexport_frames.erase(g_draw_memexport_frames.begin(), g_draw_memexport_frames.lower_bound(f.index));
    auto it = g_ib_frames.find(f.index);
    if (it == g_ib_frames.end()) {
      static std::atomic<uint32_t> missed{0};
      if (missed.fetch_add(1) < 8)
        REXLOG_INFO("[native] no executed-buffer list for frame {} (command processor swaps {}, lists {}..{})", f.index,
                    g_ib_swaps, g_ib_frames.empty() ? 0 : g_ib_frames.begin()->first,
                    g_ib_frames.empty() ? 0 : g_ib_frames.rbegin()->first);
      return false;
    }
    ibs = it->second;
    if (auto st = g_ib_state_frames.find(f.index); st != g_ib_state_frames.end()) ib_states = st->second;
    if (auto ds = g_draw_state_frames.find(f.index); ds != g_draw_state_frames.end()) draw_states = ds->second;
    if (auto dc = g_draw_consts_frames.find(f.index); dc != g_draw_consts_frames.end()) draw_consts = dc->second;
    if (auto dp = g_draw_ps_frames.find(f.index); dp != g_draw_ps_frames.end()) draw_ps = dp->second;
    if (auto dv = g_draw_vs_frames.find(f.index); dv != g_draw_vs_frames.end()) draw_vs = dv->second;
    if (auto di = g_draw_info_frames.find(f.index); di != g_draw_info_frames.end()) draw_info = di->second;
    if (auto dm = g_draw_memexport_frames.find(f.index); dm != g_draw_memexport_frames.end()) {
      draw_memexport = std::move(dm->second);
      g_draw_memexport_frames.erase(g_draw_memexport_frames.begin(), std::next(dm));
    }
  }
  t_captured_pm4.clear();
  for (const auto& c : f.commands)
    if (c.pm4) t_captured_pm4.push_back(c.pm4);
  std::sort(t_captured_pm4.begin(), t_captured_pm4.end());
  {  // Exact draw matching: the first packet at or after the capture address is not always the
    // draw's own (state flushes and block switches come first; packets spill into the next block).
    // A record counts as this draw's only when its primitive and count agree.
    std::stable_sort(draw_info.begin(), draw_info.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::stable_sort(draw_ps.begin(), draw_ps.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    uint32_t exact = 0, recovered = 0, rejected = 0;
    std::unordered_set<uint32_t> taken;
    // The pixel shader the GPU had at a draw record. Full-screen passes all draw one 3-vertex
    // rectangle: primitive and count alone cannot tell their records apart.
    // (MGSV_NO_PS_MATCH=1: recovery by primitive and count only, as before)
    static const bool ps_match = std::getenv("MGSV_NO_PS_MATCH") == nullptr;
    static const bool match_trace = std::getenv("MGSV_FRAME_TRACE") != nullptr;
    auto same_ps = [&](uint32_t addr, uint64_t mine) {
      if (!ps_match || !mine) return false;
      auto it = std::lower_bound(draw_ps.begin(), draw_ps.end(), addr, [](const auto& e, uint32_t v) { return e.first < v; });
      return it != draw_ps.end() && it->first == addr && it->second == mine;
    };
    auto other_ps = [&](uint32_t addr, uint64_t mine) {  // the record ran another pixel shader
      if (!ps_match || !mine) return false;
      auto it = std::lower_bound(draw_ps.begin(), draw_ps.end(), addr, [](const auto& e, uint32_t v) { return e.first < v; });
      return it != draw_ps.end() && it->first == addr && it->second && it->second != mine;
    };
    std::vector<Command*> pending;
    for (auto& c : f.commands) {
      c.gpu = 0;
      if (c.kind != CommandKind::kDraw || !c.pm4 || draw_info.empty()) continue;
      const DrawCommand& d = f.draws[c.index];
      const uint32_t want = (d.primitive & 0xFF) << 24 | (d.count & 0xFFFFFF);
      auto it = std::lower_bound(draw_info.begin(), draw_info.end(), c.pm4, [](const auto& e, uint32_t v) { return e.first < v; });
      if (it == draw_info.end()) continue;
      const uint64_t mine_ps = d.ps_ucode_hash;
      // (a worker draw at the end of its block continues in another block: the first record after
      // it is then the first draw of the block next in memory, sometimes with the same primitive
      // and count, and two draws took each other's records)
      const bool others = c.worker && other_ps(it->first, mine_ps);
      if (BeforeNextCaptured(c.pm4, it->first) && it->second == want && !others) { c.gpu = it->first; taken.insert(it->first); exact++; continue; }
      pending.push_back(&c);
    }
    // (after every draw's own record is claimed: a record ahead may be a later draw's)
    for (Command* pc : pending) {
      Command& c = *pc;
      const DrawCommand& d = f.draws[c.index];
      const uint32_t want = (d.primitive & 0xFF) << 24 | (d.count & 0xFFFFFF);
      const uint64_t mine_ps = d.ps_ucode_hash;
      auto it = std::lower_bound(draw_info.begin(), draw_info.end(), c.pm4, [](const auto& e, uint32_t v) { return e.first < v; });
      const bool had_candidate = BeforeNextCaptured(GpuKey(c), it->first);
      // A record after this draw with its shape may be a later draw's own (every full-screen pass
      // is one 3-vertex rectangle): taking it gave this draw that pass's render targets, or none
      // (the pixel shader check below), and the draw then wrote into the G-buffer's targets
      // (the lighting flashes). With a pixel shader, only a record that ran it is taken here.
      for (auto j = it; j != draw_info.end() && j->first - c.pm4 <= 65536; ++j)
        if (j->second == want && !taken.count(j->first) && (!ps_match || !mine_ps || same_ps(j->first, mine_ps))) {
          c.gpu = j->first;
          break;
        }
      if (match_trace)
        REXLOG_INFO("[trace] {} unmatched {} draw {:08X} p{} n{} ps {:016X}: first record {:08X} shape {:08X}, forward {:08X}",
                    f.index, c.worker ? "worker" : "main", c.pm4, d.primitive, d.count, mine_ps, it->first, it->second, c.gpu);
      if (c.gpu) { taken.insert(c.gpu); recovered++; }
      else if (had_candidate) { c.gpu = ~0u; rejected++; }
    }
    // A worker block that fills continues in another block anywhere in the ring (before the old
    // one, or more than 64 KB past it): the draw's packet then starts the new block. Give each
    // still-unmatched draw the nearest unclaimed record with its primitive and count.
    {
      std::unordered_map<uint32_t, std::vector<uint32_t>> free_records;
      uint32_t last = 0;
      for (const auto& [addr, pc] : draw_info) {
        if (addr == last) continue;
        last = addr;
        if (!taken.count(addr)) free_records[pc].push_back(addr);
      }
      for (auto& c : f.commands) {
        if (c.kind != CommandKind::kDraw || !c.pm4 || (c.gpu != 0 && c.gpu != ~0u)) continue;
        const DrawCommand& d = f.draws[c.index];
        auto fr = free_records.find((d.primitive & 0xFF) << 24 | (d.count & 0xFFFFFF));
        if (fr == free_records.end() || fr->second.empty()) continue;
        // The nearest one; one that ran this draw's pixel shader before any other.
        auto dist = [&](uint32_t a) { return a > c.pm4 ? a - c.pm4 : c.pm4 - a; };
        auto best = fr->second.end();
        bool best_ps = false;
        for (auto j = fr->second.begin(); j != fr->second.end(); ++j) {
          if (taken.count(*j)) continue;  // (claimed since by a draw's own match)
          const bool ps = same_ps(*j, d.ps_ucode_hash);
          if (best == fr->second.end() || (ps && !best_ps) || (ps == best_ps && dist(*j) < dist(*best))) best = j, best_ps = ps;
        }
        if (match_trace)
          REXLOG_INFO("[trace] {} nearest for {} draw {:08X} p{} n{} ps {:016X}: {:08X} same ps {}", f.index,
                      c.worker ? "worker" : "main", c.pm4, d.primitive, d.count, d.ps_ucode_hash,
                      best == fr->second.end() ? 0u : *best, best_ps);
        if (best == fr->second.end()) continue;
        // Within 1 MB; a worker draw's record with its pixel shader anywhere among the worker
        // blocks (they span more than 1.6 MB: a light pass whose record lay 1.006 MB away kept its
        // block's first state and the frame lost that light).
        if (dist(*best) > (c.worker && best_ps ? 16u << 20 : 1u << 20)) continue;
        if (c.gpu == ~0u) rejected--;
        c.gpu = *best;
        taken.insert(*best);
        fr->second.erase(best);
        recovered++;
      }
    }
    static const bool trace = std::getenv("MGSV_FRAME_TRACE") != nullptr;
    if (trace || f.index % 300 == 0)
      REXLOG_INFO("[native] frame {} draw matching: {} exact, {} recovered, {} rejected", f.index, exact, recovered, rejected);
    if (trace || f.index % 300 == 0) {  // GPU draws no captured command claimed (drawn by the GPU, never replayed)
      std::vector<std::pair<uint32_t, uint32_t>> orphans;
      uint32_t last = 0;
      for (const auto& [addr, pc] : draw_info) {
        if (addr == last) continue;
        last = addr;
        if (!taken.count(addr)) orphans.push_back({addr, pc});
      }
      std::string list;
      size_t shown = 0;
      for (size_t k = 0; k < orphans.size() && shown < 16; ++k) {
        if ((orphans[k].second >> 24) == 1) continue;  // memexport point draws
        ++shown;
        // The nearest captured draw at or before the orphan: its address, primitive/count and match.
        const Command* near = nullptr;
        for (const auto& c : f.commands)
          if (c.kind == CommandKind::kDraw && c.pm4 && c.pm4 <= orphans[k].first &&
              (!near || c.pm4 > near->pm4)) near = &c;
        list += fmt::format(" {:08X}:p{}:n{}", orphans[k].first, orphans[k].second >> 24, orphans[k].second & 0xFFFFFF);
        if (near) {
          const DrawCommand& d = f.draws[near->index];
          list += fmt::format("[near {:08X} p{} n{} gpu {:08X} w{}]", near->pm4, d.primitive, d.count, near->gpu, near->worker ? 1 : 0);
        }
      }
      REXLOG_INFO("[native] frame {} unclaimed GPU draws: {} of {}{}", f.index, orphans.size(), draw_info.size(), list);
    }
  }
  std::stable_sort(draw_memexport.begin(), draw_memexport.end(),
                   [](const auto& a, const auto& b) { return a.first < b.first; });
  std::stable_sort(draw_consts.begin(), draw_consts.end(),
                   [](const auto& a, const auto& b) { return a.first < b.first; });
  std::stable_sort(draw_states.begin(), draw_states.end(),
                   [](const auto& a, const auto& b) { return a.first < b.first; });
  std::stable_sort(draw_ps.begin(), draw_ps.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  if (f.index % 300 == 0 && !draw_ps.empty()) {  // MGSV probe: does the matched GPU draw use the same pixel shader?
    uint32_t same[2] = {}, diff[2] = {}, none[2] = {};
    for (const auto& c : f.commands) {
      if (c.kind != CommandKind::kDraw || !c.pm4) continue;
      const uint64_t mine = f.draws[c.index].ps_ucode_hash;
      auto it = std::lower_bound(draw_ps.begin(), draw_ps.end(), GpuKey(c), [](const auto& e, uint32_t v) { return e.first < v; });
      const int w = c.worker ? 1 : 0;
      if (it == draw_ps.end() || it->first - c.pm4 > 16384) none[w]++;
      else if (it->second == mine) same[w]++;
      else diff[w]++;
    }
    REXLOG_INFO("[native-probe] frame {} draw match by pixel shader: main {} same {} different {} none; worker {} same {} "
                "different {} none", f.index, same[0], diff[0], none[0], same[1], diff[1], none[1]);
  }
  // Ranges by start, each with the position it first executed at.
  struct Range { uint32_t begin, end, order; };
  std::vector<Range> ranges;
  ranges.reserve(ibs.size());
  for (uint32_t i = 0; i < ibs.size(); i++) ranges.push_back({ibs[i].first, ibs[i].second, i});
  std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
    return a.begin != b.begin ? a.begin < b.begin : a.order < b.order;
  });
  uint32_t max_len = 0;
  for (const auto& r : ranges) max_len = std::max(max_len, r.end - r.begin);
  auto find = [&](uint32_t pm4) -> int64_t {
    auto it = std::upper_bound(ranges.begin(), ranges.end(), pm4, [](uint32_t v, const Range& r) { return v < r.begin; });
    int64_t best = -1;
    while (it != ranges.begin()) {
      --it;
      if (pm4 - it->begin >= max_len) break;
      if (pm4 < it->end && (best < 0 || it->order < best)) best = it->order;
    }
    return best;
  };
  std::vector<std::pair<uint64_t, uint32_t>> keys;  // (order << 32 | serial position), command
  keys.reserve(f.commands.size());
  uint64_t last = 0;
  uint32_t missing = 0;
  for (uint32_t i = 0; i < f.commands.size(); i++) {
    const int64_t o = f.commands[i].pm4 ? find(f.commands[i].pm4) : -1;
    if (o >= 0) last = uint64_t(o) << 32; else missing++;
    keys.push_back({last | i, i});
  }
  if (f.index == 3000) {  // MGSV probe: this frame's command addresses and executed buffers
    std::string t;
    for (const auto& c : f.commands)
      t += c.kind == CommandKind::kDraw
               ? fmt::format(" {:08X}:{}:{}{}", c.pm4, f.draws[c.index].primitive, f.draws[c.index].count, c.worker ? "w" : "")
               : fmt::format(" {:08X}", c.pm4);
    REXLOG_INFO("[pm4-3000] {}", t);
    std::map<std::tuple<uint64_t, uint32_t, bool>, uint32_t> nodecl;
    for (const auto& c : f.commands)
      if (c.kind == CommandKind::kDraw && !f.draws[c.index].element_count)
        nodecl[{f.draws[c.index].vs_hash, f.draws[c.index].primitive, c.worker}]++;
    for (const auto& [k, n] : nodecl)
      REXLOG_INFO("[nodecl-3000] vs {:016X} prim {} {}: {}", std::get<0>(k), std::get<1>(k), std::get<2>(k) ? "worker" : "main", n);
    std::string b;
    for (const auto& r : ibs) b += fmt::format(" {:08X}-{:08X}", r.first, r.second);
    REXLOG_INFO("[ib-3000] {}", b);
  }
  if (f.index % 300 == 0) {  // MGSV probe: executed buffers holding none of this frame's commands
    std::vector<bool> hit(ibs.size(), false);
    for (const auto& c : f.commands)
      if (int64_t o = c.pm4 ? find(c.pm4) : -1; o >= 0) hit[size_t(o)] = true;
    uint32_t empty = 0;
    uint64_t empty_bytes = 0;
    std::string some;
    for (size_t i = 0; i < ibs.size(); i++)
      if (!hit[i]) {
        empty++, empty_bytes += ibs[i].second - ibs[i].first;
        if (empty <= 12) some += fmt::format(" {:08X}+{}", ibs[i].first, ibs[i].second - ibs[i].first);
      }
    REXLOG_INFO("[native-probe] frame {}: {} of {} executed buffers hold no captured command ({} KB):{}", f.index, empty,
                ibs.size(), empty_bytes >> 10, some);
  }
  // Draws without a vertex declaration: the layout of the patched vertex shader the GPU ran.
  {
    std::stable_sort(draw_vs.begin(), draw_vs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    uint32_t filled = 0, missing = 0;
    // The GPU's record of a draw is the first draw packet at or after the captured one, but only
    // before the next captured command: a draw whose packets spill into the next segment would
    // otherwise get the next list's first draw (Snake's main hair mesh took another shader's
    // layout, its positions read from the normals, and became a dithered blob over his head).
    // Last good layout per template vertex shader, for draws whose record cannot be trusted.
    struct KnownLayout { uint64_t variant; uint32_t count; VertexElement elements[kMaxVertexElements]; };
    static std::unordered_map<uint64_t, KnownLayout> known_layouts;  // (render thread only)
    for (const auto& c : f.commands) {
      if (c.kind != CommandKind::kDraw || !c.pm4) continue;
      DrawCommand& d = f.draws[c.index];
      // (point lists without a declaration are Fox's memexport passes: the emulator runs those)
      if (d.element_count || !d.vs_hash || d.primitive == 1) continue;
      const uint64_t template_hash = d.vs_hash;
      auto use_known = [&] {
        auto k = known_layouts.find(template_hash);
        if (k == known_layouts.end()) return false;
        d.element_count = k->second.count;
        std::copy(k->second.elements, k->second.elements + k->second.count, d.elements);
        d.vs_hash = k->second.variant;
        return true;
      };
      auto it = std::lower_bound(draw_vs.begin(), draw_vs.end(), GpuKey(c), [](const auto& e, uint32_t v) { return e.first < v; });
      const bool trusted = it != draw_vs.end() && BeforeNextCaptured(GpuKey(c), it->first);
      if (!trusted) { if (!use_known()) missing++; continue; }
      std::vector<uint32_t> ucode;
      {
        std::lock_guard lock(g_ib_mutex);
        auto u = g_vs_ucode.find(it->second);
        if (u != g_vs_ucode.end()) ucode = u->second;
      }
      if (ucode.empty()) { if (!use_known()) missing++; continue; }
      // Only a variant of this draw's own shader (same microcode size) gives its layout.
      const uint64_t variant = VertexShaderVariant(template_hash, it->second, ucode);
      d.element_count = variant ? DeclFromGpuUcode(template_hash, ucode, d.elements, kMaxVertexElements) : 0;
      if (!d.element_count) { if (!use_known()) missing++; continue; }
      d.vs_hash = variant;
      {
        auto& k = known_layouts[template_hash];
        k.variant = variant, k.count = d.element_count;
        std::copy(d.elements, d.elements + d.element_count, k.elements);
      }
      if (d.vs_hash == 0x4165560C1DA2F8F7ull) {
        static int logged = 0;
        if (logged++ < 2) {
          std::string t;
          for (uint32_t k = 0; k < d.element_count; k++)
            t += fmt::format(" [s{} +{} type {:06X} usage {}/{}]", d.elements[k].stream, d.elements[k].offset,
                             d.elements[k].type, d.elements[k].usage, d.elements[k].usage_index);
          std::string st;
          for (uint32_t k = 0; k < kMaxStreams; k++)
            if (d.streams[k].address) st += fmt::format(" s{}={:08X}+{}/{}", k, d.streams[k].address, d.streams[k].offset, d.streams[k].stride);
          REXLOG_INFO("[native-probe] layout from the GPU's vertex shader {:016X}:{} | streams:{}", it->second, t, st);
          std::string w;
          for (uint32_t addr = 8; addr <= 13 && 3 * addr + 2 < ucode.size(); addr++)
            w += fmt::format(" [{}: {:08X} {:08X} {:08X}]", addr, ucode[3 * addr], ucode[3 * addr + 1], ucode[3 * addr + 2]);
          REXLOG_INFO("[native-probe] GPU fetch words:{}", w);
        }
      }
      d.element_count ? filled++ : missing++;
    }
    if (f.index % 300 == 0)
      REXLOG_INFO("[native] frame {}: {} declaration-less draws got the GPU vertex shader's layout, {} did not", f.index,
                  filled, missing);
  }
  // Executed buffers holding none of this frame's commands: replay what was captured there before.
  if (false) {  // (disabled: matched transient segments; see mgsv-native-port memory)
    std::vector<bool> hit(ibs.size(), false);
    for (const auto& c : f.commands)
      if (int64_t o = c.pm4 ? find(c.pm4) : -1; o >= 0) hit[size_t(o)] = true;
    uint32_t replayed = 0;
    std::vector<bool> done(ibs.size(), false);
    for (size_t i = 0; i < ibs.size(); i++) {
      if (hit[i]) continue;
      // (the same buffer executed again, e.g. once per tile: its first execution only)
      bool seen = false;
      for (size_t k = 0; k < i && !seen; k++) seen = done[k] && ibs[k] == ibs[i];
      done[i] = true;
      if (seen) continue;
      for (auto it = g_store_index.lower_bound(ibs[i].first); it != g_store_index.end() && it->first < ibs[i].second; ++it) {
        const Command& sc = g_store.commands[it->second.index];
        CopyCommand(f, g_store, sc, sc.pm4);
        it->second.used_frame = f.index;
        keys.push_back({(uint64_t(i) << 32) | uint32_t(f.commands.size() - 1), uint32_t(f.commands.size() - 1)});
        replayed++;
      }
    }
    // Keep this frame's commands (new addresses, or a stored copy older than 300 frames).
    const size_t own = keys.size() - replayed;
    for (size_t k = 0; k < own; k++) {
      const Command& c = f.commands[keys[k].second];
      if (!c.pm4) continue;
      auto it = g_store_index.find(c.pm4);
      if (it != g_store_index.end() && f.index - it->second.stored_frame < 300) continue;
      CopyCommand(g_store, f, c, c.pm4);
      g_store_index[c.pm4] = {uint32_t(g_store.commands.size() - 1), f.index, f.index};
    }
    // Compaction: entries unused for 600 frames go once the store's arena passes 256 MB.
    if (g_store.arena.size() > (256u << 20)) {
      FramePacket fresh;
      std::map<uint32_t, Stored> index;
      for (const auto& [pm4, st] : g_store_index)
        if (f.index - st.used_frame < 600 || f.index - st.stored_frame < 600) {
          CopyCommand(fresh, g_store, g_store.commands[st.index], pm4);
          index[pm4] = {uint32_t(fresh.commands.size() - 1), st.stored_frame, st.used_frame};
        }
      g_store = std::move(fresh);
      g_store_index = std::move(index);
    }
    if (f.index % 300 == 0)
      REXLOG_INFO("[native] frame {}: {} commands replayed from earlier frames ({} stored, {} MB)", f.index, replayed,
                  g_store_index.size(), g_store.arena.size() >> 20);
  }
  std::stable_sort(keys.begin(), keys.end());
  std::vector<Command> sorted;
  sorted.reserve(f.commands.size());
  std::vector<uint32_t> sorted_order;
  sorted_order.reserve(keys.size());
  for (const auto& k : keys) sorted.push_back(f.commands[k.second]), sorted_order.push_back(uint32_t(k.first >> 32));
  f.commands.swap(sorted);
  // Worker draws inherit the render targets, EDRAM mode, window and viewport of the main device's
  // draw before them (Fox's command buffers do not set them; the GPU keeps the main stream's).
  {
    int64_t main_regs_off = -1;
    uint32_t run_surface = ~0u;  // RB_SURFACE_INFO of the previous worker draw since the last main command
    const DrawCommand* main_draw = nullptr;
    uint32_t inherited = 0, consts_patched = 0, memexport_snapped = 0;
    static const bool state_trace = std::getenv("MGSV_FRAME_TRACE") != nullptr;
    for (const auto& c : f.commands) {
      if (!c.worker && c.kind == CommandKind::kDraw && f.index == 3000) {  // probe: main draws vs GPU constants
        static int logged = 0;
        auto it = std::lower_bound(draw_consts.begin(), draw_consts.end(), GpuKey(c),
                                   [](const auto& e, uint32_t v) { return e.first < v; });
        const DrawCommand& md = f.draws[c.index];
        if (GpuKey(c) && md.vs_use && it != draw_consts.end() && it->first - GpuKey(c) <= 16384 && logged < 6) {
          logged++;
          uint32_t used = 0, differ = 0;
          const uint8_t* mine = f.arena.data() + md.vs_consts;
          for (const auto& run : md.vs_use->runs)
            for (uint32_t r = run.first; r < uint32_t(run.first + run.count); r++) {
              used++;
              for (uint32_t k = 0; k < 4; k++)
                if (be32(mine + 16 * r + 4 * k) != (*it->second)[r * 4 + k]) { differ++; break; }
            }
          REXLOG_INFO("[native-probe] main draw vs {:016X}: {} of {} used VS constants differ from the GPU", md.vs_hash,
                      differ, used);
        }
      }
      if (!c.worker) {  // the main device's state as of its latest command of any kind
        if (c.kind == CommandKind::kDraw) {
          main_regs_off = f.draws[c.index].regs;
          main_draw = &f.draws[c.index];
        } else if (c.kind == CommandKind::kClear) {
          main_regs_off = f.clears[c.index].regs;
        } else if (c.kind == CommandKind::kResolve) {
          main_regs_off = f.resolves[c.index].regs;
        }
        run_surface = ~0u;
        continue;
      }
      if (c.kind != CommandKind::kDraw || main_regs_off < 0) continue;
      DrawCommand& d = f.draws[c.index];
      d.worker = true;
      uint8_t* regs = f.arena.data() + d.regs;
      if (main_draw) {
        std::copy(std::begin(main_draw->render_targets), std::end(main_draw->render_targets), std::begin(d.render_targets));
        d.depth_stencil = main_draw->depth_stencil;
      }
      const size_t pos = size_t(&c - f.commands.data());
      const uint32_t order = pos < sorted_order.size() ? sorted_order[pos] : ~0u;
      if (f.index == 3000) {  // MGSV probe: which constants differ between capture and the GPU
        auto it = std::lower_bound(draw_consts.begin(), draw_consts.end(), GpuKey(c),
                                   [](const auto& e, uint32_t v) { return e.first < v; });
        static int logged = 0;
        if (GpuKey(c) && it != draw_consts.end() && it->first - GpuKey(c) <= 16384 && logged < 8) {
          logged++;
          std::string vsd, psd;
          for (int bank = 0; bank < 2; bank++) {
            const uint8_t* mine = f.arena.data() + (bank ? d.ps_consts : d.vs_consts);
            uint32_t n = 0;
            const ConstantUse* use = bank ? d.ps_use : d.vs_use;
            std::vector<bool> used(256, use == nullptr);
            if (use)
              for (const auto& run : use->runs)
                for (uint32_t r = run.first; r < uint32_t(run.first + run.count) && r < 256; r++) used[r] = true;
            for (uint32_t r = 0; r < 256; r++) {
              if (!used[r]) continue;
              bool differ = false;
              for (uint32_t k = 0; k < 4; k++)
                differ |= be32(mine + 16 * r + 4 * k) != (*it->second)[bank * 1024 + r * 4 + k];
              if (differ && n++ < 24) (bank ? psd : vsd) += fmt::format(" c{}", r);
            }
            (bank ? psd : vsd) += fmt::format(" ({} total)", n);
          }
          REXLOG_INFO("[native-probe] worker draw vs {:016X}: used VS differs:{} | used PS differs:{}", d.vs_hash, vsd, psd);
        }
      }
      if (false) {  // experiment (off): the GPU's constants at this draw
        auto it = std::lower_bound(draw_consts.begin(), draw_consts.end(), GpuKey(c),
                                   [](const auto& e, uint32_t v) { return e.first < v; });
        if (GpuKey(c) && it != draw_consts.end() && it->first - GpuKey(c) <= 16384) {
          for (int bank = 0; bank < 2; bank++) {
            const uint32_t at = uint32_t(f.arena.size());
            uint8_t* dst = f.arena.Grow(256 * 16);
            for (uint32_t i = 0; i < 1024; i++) {
              const uint32_t v = __builtin_bswap32((*it->second)[bank * 1024 + i]);
              std::memcpy(dst + 4 * i, &v, 4);
            }
            (bank ? d.ps_consts : d.vs_consts) = at;
          }
          regs = f.arena.data() + d.regs;  // (the arena may have moved)
          consts_patched++;
        }
      }
      if (c.pm4 && !draw_memexport.empty() && !d.is_inline) {  // skinned data as the GPU drew it
        auto it = std::lower_bound(draw_memexport.begin(), draw_memexport.end(), GpuKey(c),
                                   [](const auto& e, uint32_t v) { return e.first < v; });
        if (it != draw_memexport.end() && BeforeNextCaptured(GpuKey(c), it->first)) {
          const auto& copies = it->second;
          auto* mem = REX_KERNEL_MEMORY();
          d.snap_vertices = 0;
          // MGSV: gather the selected slice from this draw's immutable snapshot.
          SnapshotDrawDataFrom(d, f.arena, [&](uint32_t address, uint32_t size, uint32_t offset, uint32_t bytes) -> const uint8_t* {
            const uint32_t a = address & 0x1FFFFFFF;
            uint32_t bit = 0;
            for (uint32_t s = 0; s < kMaxStreams; s++)
              if (d.streams[s].address && ((d.streams[s].address + d.streams[s].offset) & 0x1FFFFFFF) == a) bit |= 1u << s;
            for (const auto& m : copies)
              if (a >= m.base && uint64_t(a) - m.base < m.size) {
                const bool fits = uint64_t(a) - m.base + size <= m.size;
                d.memexport_streams |= fits ? bit : bit << 8;
                return fits ? m.Slice(a + offset, bytes, export_scratch) : nullptr;
              }
            return mem->TranslatePhysical(address) + offset;
          });
          regs = f.arena.data() + d.regs;  // (the arena may have moved)
          memexport_snapped += d.snap_vertices != 0;
        }
      }
      const InheritState* ds = DrawState(draw_states, GpuKey(c));
      if (ds) {
        // Only this draw's own packet: when the GPU skipped it, the next record can be a D3D-internal
        // one (a half-pitch 4x-MSAA clear whose surface, stamped onto a G-buffer draw, made the
        // backend alias its stray MSAA targets over the normal and material targets: blotchy faces).
        auto gp = std::lower_bound(draw_ps.begin(), draw_ps.end(), GpuKey(c),
                                   [](const auto& e, uint32_t v) { return e.first < v; });
        const uint64_t mine = f.draws[c.index].ps_ucode_hash;
        const bool own = gp != draw_ps.end() && BeforeNextCaptured(GpuKey(c), gp->first) && (!mine || gp->second == mine);
        if (!own) ds = nullptr;
        if (!own && state_trace)
          REXLOG_INFO("[trace] {} worker draw {:08X} gpu {:08X} ps {:016X}: record is not its own (GPU ps {:016X} at {:08X})",
                      f.index, c.pm4, c.gpu, mine, gp != draw_ps.end() ? gp->second : 0, gp != draw_ps.end() ? gp->first : 0);
      } else if (state_trace) {
        REXLOG_INFO("[trace] {} worker draw {:08X} gpu {:08X} ps {:016X}: no GPU record", f.index, c.pm4, c.gpu,
                    f.draws[c.index].ps_ucode_hash);
      }
      // Pitch and MSAA must be the run's (Fox's command buffers never change targets): a record or
      // block state with another surface is a D3D-internal one (the terrain draw's 4x-MSAA clear).
      // (the worker's own captured registers never hold targets, so the reference is the previous
      // worker draw's resolved surface, or the main stream's)
      const uint32_t want = run_surface != ~0u ? run_surface : xenos_regs::Read(f.arena.data() + main_regs_off, 0x2000);
      auto sane = [&](const InheritState& st) { return !((st[0] ^ want) & 0x00033FFF); };
      if (ds && !sane(*ds)) {
        if (state_trace)
          REXLOG_INFO("[trace] {} worker draw {:08X} gpu {:08X}: record surface {:08X}, run {:08X}", f.index, c.pm4, c.gpu,
                      (*ds)[0], want);
        ds = nullptr;
      }
      if (state_trace && !ds)
        REXLOG_INFO("[trace] {} worker draw {:08X} state from {}", f.index, c.pm4,
                    order < ib_states.size() && sane(ib_states[order]) ? "its block start" : "the main device");
      if (ds) {  // the GPU's state at this draw
        for (size_t k = 0; k < std::size(kInheritRegs); k++) {
          const uint32_t gpu_reg = kInheritRegs[k];
          // (not the window scissor: the GPU's is one predicated tile's; the native draw covers both)
          if (gpu_reg == 0x2081 || gpu_reg == 0x2082) continue;
          xenos_regs::Write(regs, gpu_reg, (*ds)[k]);
        }
      } else if (order < ib_states.size() && sane(ib_states[order])) {  // the GPU's own state where this block starts
        const InheritState& st = ib_states[order];
        for (size_t k = 0; k < std::size(kInheritRegs); k++) {
          const uint32_t gpu_reg = kInheritRegs[k];
          // Not the window scissor either: at a block start it is one predicated tile's (half the
          // screen, the seam at row 384 of 720); the native replay draws the whole frame at once.
          if (gpu_reg == 0x2081 || gpu_reg == 0x2082) continue;
          xenos_regs::Write(regs, gpu_reg, st[k]);
        }
      } else {
        const uint8_t* main_regs = f.arena.data() + main_regs_off;
        for (uint32_t r = 0x2000; r < 0x2013; r++) xenos_regs::Write(regs, r, xenos_regs::Read(main_regs, r));
        for (uint32_t r = 0x210F; r <= 0x2114; r++) xenos_regs::Write(regs, r, xenos_regs::Read(main_regs, r));
        xenos_regs::Write(regs, 0x2208, xenos_regs::Read(main_regs, 0x2208));
      }
      run_surface = xenos_regs::Read(regs, 0x2000);
      inherited++;
    }
    if (f.index % 300 == 0) {
      uint32_t workers = 0;
      for (const auto& c : f.commands) workers += c.worker;
      REXLOG_INFO("[native] frame {}: {} worker commands, {} draws inherited main render state, {} got GPU constants, {} constants from the main device, {} skinned copies", f.index, workers, inherited, consts_patched, std::exchange(g_consts_from_main, 0), memexport_snapped);
    }
  }
  static std::atomic<uint32_t> logged{0};
  if (logged.fetch_add(1) < 6 || f.index % 300 == 0)
    REXLOG_INFO("[native] frame {} ordered by GPU execution: {} commands, {} indirect buffers, {} not found",
                f.index, keys.size(), ibs.size(), missing);
  {  // a frame that lost the worker commands the previous one had (the world vanishing for a frame)
    static uint32_t prev_workers = 0;
    static std::atomic<uint32_t> drops{0};
    uint32_t workers = 0;
    for (const auto& c : f.commands) workers += c.worker;
    if (prev_workers > 50 && workers * 4 < prev_workers && drops.fetch_add(1) < 200)
      REXLOG_WARN("[native] frame {}: worker commands dropped {} -> {} ({} commands, {} indirect buffers, {} not found)",
                  f.index, prev_workers, workers, keys.size(), ibs.size(), missing);
    static const bool trace = std::getenv("MGSV_FRAME_TRACE") != nullptr;
    if (trace) REXLOG_INFO("[trace] {} workers {} commands {} ibs {} missing {}", f.index, workers, keys.size(), ibs.size(), missing);
    prev_workers = workers;
  }
  return true;
}
}  // namespace mgsv::native

extern "C" __attribute__((visibility("default"))) void rex_skip_rendering_ib(uint32_t address, uint32_t dwords,
                                                                           const uint32_t* regs) {
  using namespace mgsv::native;
  std::lock_guard lock(g_ib_mutex);
  g_ib_current.push_back({address, address + dwords * 4});
  InheritState st{};
  if (regs)
    for (size_t k = 0; k < std::size(kInheritRegs); k++) st[k] = regs[kInheritRegs[k]];
  g_ib_state_current.push_back(st);
}

extern "C" __attribute__((visibility("default"))) void rex_skip_rendering_draw_info(uint32_t address, uint32_t prim,
                                                                                  uint32_t count) {
  using namespace mgsv::native;
  std::lock_guard lock(g_ib_mutex);
  g_draw_info_current.push_back({address, (prim & 0xFF) << 24 | (count & 0xFFFFFF)});
}

extern "C" __attribute__((visibility("default"))) void rex_skip_rendering_draw(uint32_t address, const uint32_t* regs,
                                                                             uint64_t ps_hash, uint64_t vs_hash,
                                                                             const uint32_t* vs_ucode, uint32_t vs_dwords) {
  using namespace mgsv::native;
  InheritState st{};
  for (size_t k = 0; k < std::size(kInheritRegs); k++) st[k] = regs[kInheritRegs[k]];
  std::shared_ptr<AluConsts> consts;
  // (probe data, read only by diagnostics: 8 KB copied per worker draw; MGSV_CONST_PROBE=1 to collect)
  static const bool const_probe = std::getenv("MGSV_CONST_PROBE") != nullptr;
  if (const_probe && ((address >= 0x1D7E0000 && address < 0x1D870000) || g_ib_swaps == 3000)) {
    consts = std::make_shared<AluConsts>();
    std::memcpy(consts->data(), regs + 0x4000, sizeof(AluConsts));
  }
  std::lock_guard lock(g_ib_mutex);
  g_draw_state_current.push_back({address, st});
  g_draw_ps_current.push_back({address, ps_hash});
  g_draw_vs_current.push_back({address, vs_hash});
  if (vs_hash && vs_ucode && vs_dwords && !g_vs_ucode.count(vs_hash)) g_vs_ucode[vs_hash].assign(vs_ucode, vs_ucode + vs_dwords);
  if (consts) g_draw_consts_current.push_back({address, std::move(consts)});
  // Memexport ranges written since the last draw: copied now, before anything overwrites them.
  if (!g_memexport_dirty.empty()) {
    for (auto& [base, size, hold] : g_memexport_dirty) {
      // A newer write replaces every older copy it overlaps.
      std::erase_if(g_memexport_live, [&](const MemexportCopy& m) { return m.base < base + size && base < m.base + m.size; });
      g_memexport_live.push_back({base, size, std::move(hold), g_ib_swaps});
    }
    g_memexport_dirty.clear();
  }
  if (g_memexport_live.empty() || g_ib_swaps < g_export_floor) return;  // MGSV: late packet.
  std::vector<MemexportCopy> used;
  for (uint32_t k = 0; k < 96; k++) {  // vertex fetch constants
    const uint32_t w0 = regs[0x4800 + 2 * k], w1 = regs[0x4801 + 2 * k];
    if ((w0 & 3) != 3) continue;
    const uint32_t lo = w0 & 0x1FFFFFFC, hi = lo + ((w1 >> 2) & 0xFFFFFF) * 4;
    for (const auto& m : g_memexport_live)
      if (lo < m.base + m.size && m.base < hi &&
          std::none_of(used.begin(), used.end(), [&](const MemexportCopy& u) { return u.base == m.base; }))
        used.push_back(m);
  }
  if (!used.empty()) g_draw_memexport_current.push_back({address, std::move(used)});
}

// The command processor wrote a memexport result into guest memory (rexglue-sdk, MGSV).
extern "C" __attribute__((visibility("default"))) void rex_memexport_written(uint32_t address, uint32_t size) {
  {  // MGSV diagnostic: sizes of the first exports (rejected ones too)
    static std::atomic<uint32_t> logged{0};
    if (logged.fetch_add(1) < 60) REXLOG_INFO("[memexport] written {:08X} size {}", address, size);
  }
  using namespace mgsv::native;
  std::lock_guard lock(g_ib_mutex);
  address &= 0x1FFFFFFF;
  // MGSV: the physical page lookup covers only the 512 MB guest aperture.
  if (!size || size > (8u << 20) || size > (1u << 29) - address) {
    if (!g_memexport_queued.empty() && g_memexport_queued.front().base == address && g_memexport_queued.front().size == size)
      g_memexport_queued.pop_front();
    return;
  }
  g_memexport_calls++;
  // MGSV: compare with the previous version of each page (SnapshotExport shares identical pages).
  auto pages = SnapshotExport(address, REX_KERNEL_MEMORY()->TranslatePhysical(address), size);
  // A queued range gets its bytes (in queue order); an unannounced one (the synchronous path) is
  // copied now and used from the next draw on.
  if (!g_memexport_queued.empty() && g_memexport_queued.front().base == address && g_memexport_queued.front().size == size) {
    g_memexport_queued.front().hold->pages = std::move(pages);
    g_memexport_queued.pop_front();
    return;
  }
  if (!g_memexport_queued.empty()) {
    static std::atomic<uint32_t> mismatched{0};
    if (mismatched.fetch_add(1) < 10)
      REXLOG_WARN("[memexport] written {:08X}+{} does not match queued {:08X}+{}", address, size,
                  g_memexport_queued.front().base, g_memexport_queued.front().size);
  }
  auto hold = std::make_shared<ExportHold>();
  hold->pages = std::move(pages);
  g_memexport_dirty.push_back({address, size, std::move(hold)});
}

// The command processor queued a memexport readback (rexglue-sdk, MGSV): it lands later, through
// rex_memexport_written, but the draws from here on already read this version.
extern "C" __attribute__((visibility("default"))) void rex_memexport_queued(uint32_t address, uint32_t size) {
  using namespace mgsv::native;
  address &= 0x1FFFFFFF;
  std::lock_guard lock(g_ib_mutex);
  auto hold = std::make_shared<ExportHold>();
  if (!size || size > (8u << 20) || size > (1u << 29) - address) {
    g_memexport_queued.push_back({address, size, std::move(hold)});  // (written ignores it too)
    return;
  }
  g_memexport_queued.push_back({address, size, hold});
  g_memexport_dirty.push_back({address, size, std::move(hold)});
}
