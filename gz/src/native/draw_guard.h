// mgsv - copy-on-write protection of the guest memory queued draws read.
//
// The renderer records a frame after the game finished building it, and reads each draw's vertex
// and index data from guest memory then. Meanwhile the game keeps going: it refills its rotating
// index rings and streams meshes in place, assuming the GPU finished those frames already. On the
// iPhone (10-14 ms a frame to record) the renderer then read half-rewritten meshes: huge stretched
// triangles for one frame, in the shadow map too (12-03: ~1 every 40 s around Mirror Park).
//
// Each draw marks the guest pages it reads as used by its frame, and those pages are write-
// protected (the SDK's physical access callbacks). The game's first write to one faults into
// OnWrite before the write lands: if a finished frame that is not recorded yet uses the page, its
// old contents are saved, tagged with the frame being built. When the renderer reads for a draw
// of frame F it gets the bytes as they were before any write made while a later frame was being
// built. The frame still being built reads live memory: the game fills some buffers after the
// D3D call, which the real GPU (running behind) reads filled.

#pragma once

#include <cstdint>
#include <vector>

namespace mgsv::native::draw_guard {

// --mgsv_native_draw_guard (macOS/iOS by default).
bool Enabled();
// A fingerprint of the write faults seen on [physical, physical + size)'s pages: unchanged means
// no write reached a protected page of it since (the game thread's buffer samples are reused).
uint64_t WriteEpochs(uint32_t physical, uint32_t size);

// Every page of [physical, physical + size) is write-protected now: a write since would have moved
// WriteEpochs (false below the tracked range).
bool Protected(uint32_t physical, uint32_t size);

// Game thread, at each draw: [physical, physical + size) is read by a draw of `frame` (the frame
// being built). Its pages are write-protected from the frame's swap on (BeginFrame).
void Use(uint32_t physical, uint32_t size, uint64_t frame);

// Command processor, when it reaches the GPU fence after draw `draw` (its index in the frame) of
// `frame`: the game may reuse [physical, physical + size) from now on. For the frame still being
// built only (the later frames' writes are covered by Use): its pages are saved at the next write,
// for this draw and the earlier ones, while its later draws read the new bytes. Before the fence
// a write is the game filling the buffer, which the draw must read (the real GPU runs behind).
void Fenced(uint32_t physical, uint32_t size, uint64_t frame, uint32_t draw);

// Game thread, at each swap: `frame` is the frame now being built.
void BeginFrame(uint64_t frame);

// Render thread: frames up to `frame` are recorded (their saved pages can go).
void Recorded(uint64_t frame);

// [physical, physical + size) as draw `draw` (its index) of `frame` must read it: the live bytes,
// or a copy in `scratch` with the pages saved for it laid over (*copied set). Null for an
// unmapped address.
const uint8_t* View(uint32_t physical, uint32_t size, uint64_t frame, uint32_t draw, std::vector<uint8_t>& scratch,
                    bool* copied = nullptr);

// Counters since the last call (the renderer's 10 s log line).
struct Stats {
  uint64_t faults = 0, saved = 0, dropped = 0, views = 0, armed_runs = 0, released = 0;
  uint64_t age[6] = {}, unarmed = 0;  // faults by frames since the page's last draw: 0, 1, 2, 3-8, 9+, never
  uint32_t held = 0;
};
Stats TakeStats();
uint64_t FaultsTotal();  // write faults since the start (the A/B log)
// Moves whenever a write notification ran for any page (a fault, an early release): while it
// stands since a buffer's Use, that Use need not be repeated in the same frame and the buffer's
// WriteEpochs and Protected are unchanged or stricter.
uint64_t Generation();

}  // namespace mgsv::native::draw_guard
