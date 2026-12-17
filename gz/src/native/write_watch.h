// mgsv - which guest physical pages were written since a cached copy was checked.
//
// The texture and vertex/index caches can skip re-hashing a copy's guest bytes while no page under
// it was written. Every page keeps the epoch in which it was last seen written; a copy stores
// Watch() when it reads (hashes) its bytes and is unchanged while Clean() holds. Anything unsure
// counts as written, so mistakes only cost hashing. On macOS and iOS there is no kernel facility to
// do this cheaply, so Enabled() is false and the caches hash (write_watch.cpp).

#pragma once

#include <cstdint>

namespace mgsv::native::write_watch {

// False when watching is unsupported (always, on Apple platforms).
bool Enabled();

// Render thread, once a frame before any lookup: collects the pages written since the last call.
void Harvest();

// Before a copy is made from [physical, physical + size): makes sure its pages are watched and
// returns the epoch to store with the copy (0: not watched, never clean).
uint64_t Watch(uint32_t physical, uint32_t size);

// Diagnostic (verify): written since the last harvest, so the next harvest sees it.
bool Pending(uint32_t physical, uint32_t size);

// True if no page of [physical, physical + size) was written after `epoch`.
bool Clean(uint32_t physical, uint32_t size, uint64_t epoch);

// Marks a range the host wrote through the physical view (not watched).
void Touch(uint32_t physical, uint32_t size);

// Since the last call: harvests, pages seen written, ms spent harvesting.
struct Stats {
  uint64_t harvests, pages;
  double ms;
};
Stats TakeStats();

}  // namespace mgsv::native::write_watch
