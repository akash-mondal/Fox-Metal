// mgsv - one guest frame as recorded for the native renderer.
//
// Guest threads append commands between two Swaps; the render thread replays them. Bulky
// per-command state (register shadow, constants, index data) lives in the packet's byte arena
// and is referenced by offset, so a frame is two allocations however many draws it has.

#pragma once

#include <atomic>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

namespace mgsv::native {

// Copied verbatim from the D3D device at draw time (offsets in d3d_map.h).
constexpr uint32_t kRegShadowBegin = 10112;  // bool/loop constants, then register blocks
constexpr uint32_t kRegShadowEnd = 11008;
constexpr uint32_t kRegShadowSize = kRegShadowEnd - kRegShadowBegin;
constexpr uint32_t kFetchSize = 32 * 6 * 4;
constexpr uint32_t kAluSize = 256 * 16;
constexpr uint32_t kMaxVertexElements = 16;
constexpr uint32_t kMaxStreams = 4;

struct VertexElement {  // D3DVERTEXELEMENT9 as the XDK stores it (host-endian copy)
  uint16_t stream, offset;
  uint32_t type;
  uint8_t method, usage, usage_index, pad;
};

struct StreamBinding {
  uint32_t address = 0;  // guest physical
  uint32_t size = 0;     // bytes, from the vertex buffer's fetch constant
  uint32_t offset = 0, stride = 0;
  uint32_t endian = 0;   // fetch constant endian mode (xenos::Endian)
  uint32_t sample = 0;   // CaptureSample of [address, address + size) at the D3D call
};

// A small fingerprint of a buffer (16 runs of 16 bytes), taken at the D3D call and again when the
// renderer is about to replace a buffer that had been stable: unequal means the game rewrote that
// memory after issuing the draw (ValidateBuffer).
inline uint32_t CaptureSample(const uint8_t* p, uint32_t size) {
  uint32_t h = 2166136261u ^ size;
  if (!p) return h;
  for (uint32_t k = 0; k < 16; k++) {
    const uint32_t at = uint32_t(uint64_t(size) * k / 16);
    for (uint32_t b = 0; b < 16 && at + b < size; b++) h = (h ^ p[at + b]) * 16777619u;
  }
  return h;
}

enum class CommandKind : uint8_t { kDraw, kClear, kResolve, kQuery };

struct ConstantUse;  // shaders.h

struct DrawCommand {
  bool indexed = false;
  bool index32 = false;
  uint32_t primitive = 0;
  int32_t base_vertex = 0;
  uint32_t start = 0, count = 0;
  uint32_t index_address = 0, index_size = 0;  // guest physical, bytes
  uint32_t index_sample = 0;                   // CaptureSample of the index buffer at the D3D call
  // BeginVertices/EndVertices draws: stream 0 is CPU-written data copied into the arena.
  uint32_t inline_vertices = 0, inline_size = 0;
  // BeginIndexedVertices draws: the CPU-written indices, copied into the arena as well.
  uint32_t inline_indices = 0, inline_index_size = 0;
  bool is_inline = false;
  uint64_t vs_hash = 0, ps_hash = 0;
  uint64_t ps_ucode_hash = 0;  // Xenia's key, for comparisons with the emulator
  uint32_t regs = 0, fetch = 0, vs_consts = 0, ps_consts = 0;  // arena offsets
  // Float constant registers the shaders read: only these are copied (blocks are kAluSize, the rest
  // undefined).
  uint16_t vs_const_count = 256, ps_const_count = 256;
  const ConstantUse* vs_use = nullptr;  // the registers each shader reads (shaders.h); null = all
  const ConstantUse* ps_use = nullptr;
  uint32_t element_count = 0;
  VertexElement elements[kMaxVertexElements];
  StreamBinding streams[kMaxStreams];
  uint32_t render_targets[4] = {}, depth_stencil = 0;  // guest surface objects
  uint64_t data_hash = 0;  // sampled hash of the vertex/index data at capture (DrawDataHash)
  bool worker = false;  // MGSV: recorded on a Fox worker device (dump diagnostics)
  // --mgsv_native_snapshot_draws: the vertices the draw reaches and its index slice, copied into the
  // arena at the D3D call (snap_index holds indices [start, start + count)).
  uint32_t snap_first = 0, snap_vertices = 0;  // vertices [snap_first, snap_first + snap_vertices)
  uint32_t memexport_streams = 0;  // diagnostic: bit s = stream s read from a skinning copy, bit 8+s = copy too small
  uint32_t snap_stream[kMaxStreams] = {};
  uint32_t snap_stream_bytes[kMaxStreams] = {};  // bytes copied of each (from vertex snap_first)
  uint32_t snap_index = 0, snap_index_size = 0;
};

// Hash of the exact guest bytes a draw reads (its index slice and the vertex range those indices
// reach, sampled to 32 places per range), to see whether the game rewrote that memory between the
// D3D call and the renderer reading it.
template <typename Translate>
uint64_t DrawDataHash(const DrawCommand& d, Translate&& physical) {
  uint64_t h = 1469598103934665603ull;
  auto mix = [&](const uint8_t* p, uint32_t size) {
    if (!p || !size) return;
    for (uint32_t k = 0; k < 32; k++) {
      uint32_t at = uint32_t(uint64_t(size) * k / 32);
      for (uint32_t b = 0; b < 16 && at + b < size; b++) h = (h ^ p[at + b]) * 1099511628211ull;
    }
  };
  if (d.is_inline) return h;
  uint32_t first = d.start, last = d.start + d.count;  // vertex range [first, last)
  if (d.indexed && !d.inline_index_size) {
    uint32_t isz = d.index32 ? 4 : 2;
    if (uint64_t(d.start + d.count) * isz > d.index_size) return h;
    const uint8_t* ip = physical(d.index_address);
    if (!ip) return h;
    ip += size_t(d.start) * isz;
    mix(ip, d.count * isz);
    first = ~0u, last = 0;
    for (uint32_t i = 0; i < d.count; i++) {
      uint32_t v = isz == 4 ? (uint32_t(ip[4 * i]) << 24 | uint32_t(ip[4 * i + 1]) << 16 | uint32_t(ip[4 * i + 2]) << 8 | ip[4 * i + 3])
                            : (uint32_t(ip[2 * i]) << 8 | ip[2 * i + 1]);
      if (d.index32 || v != 0xFFFF) first = std::min(first, v), last = std::max(last, v + 1);
    }
    if (first >= last) return h;
    first += uint32_t(d.base_vertex), last += uint32_t(d.base_vertex);
  }
  for (const auto& s : d.streams) {
    if (!s.address || !s.stride) continue;
    uint64_t lo = s.offset + uint64_t(first) * s.stride, hi = s.offset + uint64_t(last) * s.stride;
    if (hi > s.size || lo >= hi) continue;
    mix(physical(s.address) + lo, uint32_t(hi - lo));
  }
  return h;
}

struct ClearCommand {
  uint32_t flags = 0, color = 0, stencil = 0;
  float z = 1.0f;
  uint32_t regs = 0;  // arena offset of the register shadow (which RT is bound)
  // D3DRECTs passed to Clear (x1, y1, x2, y2); none: the whole viewport. The phone pass clears
  // only its corner of the screen this way.
  static constexpr uint32_t kMaxRects = 8;
  uint32_t rect_count = 0;
  int32_t rects[kMaxRects][4] = {};
};

struct ResolveCommand {
  uint32_t flags = 0, dest_texture = 0, regs = 0;
  uint32_t source_rect[4] = {};  // x1, y1, x2, y2 when has_rect
  bool has_rect = false;
  uint32_t dest_point[2] = {};  // destination x, y when has_point
  bool has_point = false;
  float clear_color[4] = {};  // for D3DRESOLVE_CLEARRENDERTARGET
  float clear_z = 0.0f;       // for D3DRESOLVE_CLEARDEPTHSTENCIL
  uint32_t dest_level = 0, dest_face = 0;  // mip level and cube face / array slice
  uint32_t dest_words[13] = {};  // dest texture object header + fetch constant (layout check)
};

// D3D occlusion query Issue(BEGIN / END). The native renderer counts the samples the draws between
// them pass and publishes the count for the guest's GetData (see PublishQueryResult).
struct QueryCommand {
  uint32_t query = 0;   // guest D3DQuery object
  uint32_t serial = 0;  // which END of that query (counts per query object)
  bool begin = false;
};

struct Command {
  CommandKind kind;
  uint32_t index;  // into the per-kind vector
  // Guest physical PM4 write address when captured: inside a D3D command buffer while the game
  // records one (see OnCommandBufferRun); 0 for commands replayed from a recorded buffer.
  uint32_t pm4 = 0;
  // MGSV: guest physical position in the primary ring where this command executes (worker commands:
  // pm4; main-device commands: where Direct3D put the INDIRECT_BUFFER of their segment); 0 = not
  // known yet. The frame is sorted by (ring distance, serial) at Swap.
  uint32_t ring_pos = 0, serial = 0;
  // MGSV: recorded on one of Fox's worker devices (inherits render-target state when it executes).
  bool worker = false;
  // MGSV: the executed draw packet matched to this command by primitive and count (OrderByExecution);
  // 0 = not resolved (use pm4), ~0u = no GPU record agrees (use no per-draw GPU data).
  uint32_t gpu = 0;
};

// Append-only bytes without std::vector's zero fill: a frame pushes tens of MB of register
// shadows and constants, and packets are recycled (TakeSpare), so the capacity is kept.
inline std::atomic<uint64_t> g_arena_grows{0}, g_arena_grow_bytes{0};  // stats: reallocations, bytes moved
// Largest capacity any arena reached: a new arena starts there instead of doubling up from 4 MB
// (each growth copied tens of MB in the open world: a hitch whenever a new packet was made).
inline std::atomic<size_t> g_arena_peak{0};

class ByteArena {
 public:
  ByteArena() = default;
  // peak null: the arena starts at 1 MB and does not follow or raise g_arena_peak. The arenas of
  // fence copies (capture.cpp) are made so (11-27, iPhone): they shared the packets' peak, so after
  // one burst of copies at start-up every new packet and fence arena began at 64 MB.
  explicit ByteArena(std::atomic<size_t>* peak) : peak_(peak) {}
  uint8_t* data() { return buf_.get(); }
  const uint8_t* data() const { return buf_.get(); }
  size_t size() const { return size_; }
  size_t capacity() const { return cap_; }
  void clear() { size_ = 0; }
  void Shrink(size_t n) { size_ -= std::min(n, size_); }
  uint8_t* Grow(size_t n) {
    uint8_t* p = TryGrow(n);
    if (!p) throw std::bad_alloc();
    return p;
  }
  // nullptr when the larger buffer cannot be had (iPhone: a free account's address space runs out
  // of room for one contiguous block long before memory does); the arena is then unchanged.
  uint8_t* TryGrow(size_t n) {
    if (size_ + n > cap_) {
      size_t cap = std::max(size_ + n, cap_         ? cap_ * 2
                                       : peak_ ? std::max(size_t(4) << 20, peak_->load())
                                               : size_t(1) << 20);
      std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[cap]);
      if (!buf) return nullptr;
      if (size_) std::memcpy(buf.get(), buf_.get(), size_);
      g_arena_grows++, g_arena_grow_bytes += size_;
      buf_ = std::move(buf);
      cap_ = cap;
      if (peak_)
        for (size_t peak = peak_->load(); cap > peak && !peak_->compare_exchange_weak(peak, cap);) {}
    }
    uint8_t* p = buf_.get() + size_;
    size_ += n;
    return p;
  }

 private:
  std::unique_ptr<uint8_t[]> buf_;
  size_t size_ = 0, cap_ = 0;
  std::atomic<size_t>* peak_ = &g_arena_peak;
};

struct FramePacket {
  uint64_t index = 0;
  std::vector<Command> commands;
  std::vector<DrawCommand> draws;
  std::vector<ClearCommand> clears;
  std::vector<ResolveCommand> resolves;
  std::vector<QueryCommand> queries;
  ByteArena arena;
  // Draw data the command processor copied at GPU fences (capture.cpp ApplyFenceCopies): handed
  // over whole, addressed with kFenceBit set in the offset.
  ByteArena fence_arena{nullptr};
  static constexpr uint32_t kFenceBit = 0x80000000u;
  uint32_t front_buffer = 0;  // guest texture object passed to Swap

  uint32_t Push(const void* data, uint32_t size) {
    uint32_t at = uint32_t(arena.size());
    std::memcpy(arena.Grow(size), data, size);
    return at;
  }
  // Empties the packet but keeps every buffer's capacity for the next frame.
  void Clear() {
    index = 0;
    commands.clear();
    draws.clear();
    clears.clear();
    resolves.clear();
    queries.clear();
    arena.clear();
    fence_arena.clear();
    front_buffer = 0;
  }
  const uint8_t* At(uint32_t offset) const {
    return offset & kFenceBit ? fence_arena.data() + (offset & ~kFenceBit) : arena.data() + offset;
  }
};

}  // namespace mgsv::native
