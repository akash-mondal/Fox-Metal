// mgsv - copy-on-write protection of the guest memory queued draws read (see draw_guard.h).

#include "draw_guard.h"

#include <rex/cvar.h>
#include <rex/kernel.h>
#include <rex/logging.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <rex/thread/mutex.h>

#include <TargetConditionals.h>
// The iPhone too (12-06, #7): without it the phone copied 2-4 MB of queued draw data a frame (fence
// copies; M5 in the iPhone's configuration: record 11.2 -> 3.5 ms, process CPU 87.9 -> 82.5%). It
// was off there from 12-04 for pause-menu crashes (half-built Scaleform objects), but those began
// on 12-02, before the guard existed, with the fence waits (off on the iPhone since) and came with
// the HUD scaling's safe-zone writes (since removed); guard on with the waits off opened the menu
// every time on 12-04.
#define MGSV_DRAW_GUARD_DEFAULT true

REXCVAR_DEFINE_BOOL(mgsv_native_draw_guard, MGSV_DRAW_GUARD_DEFAULT, "MGSV",
                    "Write-protect the guest memory of queued draws and save a page's old contents when the "
                    "game writes it before the draw is recorded (no torn meshes); read at start");

REXCVAR_DEFINE_BOOL(mgsv_native_draw_guard_release, true, "MGSV",
                    "Draw guard: pages the game rewrites every frame or two are unprotected as soon as the "
                    "frames that read them are recorded, instead of at the game's next write (a fault each)");

// 12-06, a tank downtown with five stars (M5): ~240 write faults a frame, 97% of them the game
// writing a page that a draw of the frame still being built had read. It fills its dynamic buffers
// batch by batch between the draws (write, draw, write the next vertices on the same page, draw):
// every draw protected the page again and every fill faulted, never with anything to save (a fill
// before the frame is finished is read by the real GPU too). The signal, the SDK's handler and the
// protect calls were about a fifth of the game's render thread.
REXCVAR_DEFINE_BOOL(mgsv_native_draw_guard_defer, true, "MGSV",
                    "Draw guard: the pages a frame's draws read are write-protected when the frame is finished "
                    "(its swap) instead of at each draw; a GPU fence still protects at once (live)");

namespace mgsv::native::draw_guard {
namespace {

constexpr uint32_t kPhysicalSize = 0x20000000;
constexpr uint32_t kPageShift = 12;
constexpr uint32_t kPageSize = 1u << kPageShift;
constexpr uint32_t kPages = kPhysicalSize >> kPageShift;
// The SDK does not watch the first 16 MB through its 7F window (write_watch.cpp): never tracked.
constexpr uint32_t kFirstPage = 0x01000000 >> kPageShift;
#if defined(__APPLE__) && TARGET_OS_IPHONE
constexpr uint32_t kSlots = 4096;  // 16 MB of saved pages
#else
constexpr uint32_t kSlots = 8192;
#endif
constexpr uint32_t kNone = ~0u;

std::once_flag g_init;
bool g_ready = false;

// Per page: the last two frames that read it (frame + 1; 0: none), written by the game's render
// thread only. Read by OnWrite on whichever game thread faults.
std::unique_ptr<std::atomic<uint64_t>[]> g_last, g_prev;
std::unique_ptr<std::atomic<uint64_t>[]> g_armed;  // bit per page: write-protected by Use or Fenced
// --mgsv_native_draw_guard_defer: the pages read by the frame being built that are not protected
// yet (a bit per page and the list), armed by BeginFrame. The game's render thread only.
std::unique_ptr<uint64_t[]> g_queued;
std::vector<uint32_t> g_queue;
// Per page: the latest draw of the frame being built whose GPU fence was reached and that reads
// it, as (frame + 1) << 24 | (draw + 1), written by the command processor (Fenced).
std::unique_ptr<std::atomic<uint64_t>[]> g_fenced;
std::unique_ptr<std::atomic<uint8_t>[]> g_saved;   // per page: slots holding it
std::unique_ptr<uint32_t[]> g_head;                 // per page: newest slot, kNone (under g_lock)
std::atomic<uint64_t> g_building{0};                // frame the game is building
std::atomic<uint64_t> g_floor{0};                   // frames below are recorded
// Of the frame being built: how many of its draws had their fence reached, (frame + 1) << 24 | count.
std::atomic<uint64_t> g_fence_count{0};
constexpr uint32_t kDrawBits = 24;
constexpr uint64_t kDrawMask = (uint64_t(1) << kDrawBits) - 1;

struct Slot {
  uint32_t page = 0, next = kNone;
  uint64_t frame = 0;   // saved while this frame was being built
  uint32_t fenced = 0;  // ...after the fences of its first `fenced` draws: those read these bytes too
  bool used = false;
};
std::unique_ptr<Slot[]> g_slots;
std::unique_ptr<uint8_t[]> g_data;  // kSlots pages
std::unique_ptr<uint32_t[]> g_free;
uint32_t g_free_count = 0;
std::atomic<uint32_t> g_held{0};

// OnWrite runs in the SDK's fault handler: a spinlock, no allocation, no blocking calls.
std::atomic_flag g_lock = ATOMIC_FLAG_INIT;
struct SpinLock {
  SpinLock() {
    while (g_lock.test_and_set(std::memory_order_acquire)) {
    }
  }
  ~SpinLock() { g_lock.clear(std::memory_order_release); }
};

std::atomic<uint64_t> g_faults{0}, g_saves{0}, g_drops{0}, g_views{0}, g_runs{0}, g_released{0};
std::atomic<uint64_t> g_faults_total{0};
// Moves at every write notification (a fault, a release, another watcher's): while it stands, no
// page lost its protection and no write epoch moved (capture.cpp skips a repeat draw's Use).
std::atomic<uint64_t> g_generation{1};
// Faults by how long ago the written system page was last read by a draw: the frame being built,
// 1, 2, 3-8, 9+ frames before it, never; and of all of them, those with no page armed there.
std::atomic<uint64_t> g_fault_age[6], g_fault_unarmed{0};

// Hot pages. The game refills its dynamic buffers (rings of vertices and indices) every frame or
// two, long after the frame that drew from them was recorded: each such write faulted only to find
// nothing to save (12-06, a tank downtown with five stars on the M5: 183 faults a frame, under 15%
// of them saving a page; the signal, the SDK's handler and its two system calls were ~15% of the
// game's render thread, the busiest thread there). A page earns kHeatPerFault credits per fault;
// arming it spends one, and while it has kHotHeat or more it is released again (Release) by the
// render thread as soon as the frames that read it are recorded: the game's next write then goes
// straight through. A page written once and then left alone (a mesh streamed in) spends its
// credits in one release and stays protected after that.
std::unique_ptr<std::atomic<uint8_t>[]> g_heat;
constexpr uint32_t kHeatPerFault = 32, kHotHeat = 32, kHeatMax = 224;
// Arming a page and releasing hot ones exclude each other. OnWrite never takes it (it runs under
// the SDK's global lock, which both of those take inside).
std::mutex g_arm_mutex;
std::vector<uint32_t> g_hot_armed;  // under g_arm_mutex: hot pages armed, to release once recorded
thread_local bool t_releasing = false;  // Release's notifications: not the game's writes
constexpr uint32_t kEpochCells = 1u << 16;  // 4 KB pages, folded
std::atomic<uint32_t> g_epochs[kEpochCells];

std::pair<uint32_t, uint32_t> OnWrite(void*, uint32_t physical, uint32_t length, bool) {
  g_generation.fetch_add(1, std::memory_order_seq_cst);
  if (physical >= kPhysicalSize || !length) return {physical, length};
  if (!t_releasing) {
    g_faults.fetch_add(1, std::memory_order_relaxed);
    g_faults_total.fetch_add(1, std::memory_order_relaxed);
    const uint32_t a = physical >> kPageShift;
    const uint32_t b = uint32_t(std::min<uint64_t>((uint64_t(physical) + length - 1) >> kPageShift, kPages - 1));
    {
      uint64_t newest = 0;
      bool armed = false;
      for (uint32_t pg = a; pg <= b; pg++) {
        newest = std::max(newest, g_last[pg].load(std::memory_order_relaxed));
        armed |= (g_armed[pg >> 6].load(std::memory_order_relaxed) >> (pg & 63)) & 1;
      }
      const uint64_t now = g_building.load(std::memory_order_relaxed) + 1;
      const uint64_t age = newest ? (now > newest ? now - newest : 0) : ~0ull;
      g_fault_age[!newest ? 5 : age == 0 ? 0 : age == 1 ? 1 : age == 2 ? 2 : age <= 8 ? 3 : 4].fetch_add(1, std::memory_order_relaxed);
      if (!armed) g_fault_unarmed.fetch_add(1, std::memory_order_relaxed);
    }
    for (uint32_t pg = a; pg <= b; pg++) {
      const uint32_t heat = g_heat[pg].load(std::memory_order_relaxed);
      g_heat[pg].store(uint8_t(std::min(heat + kHeatPerFault, kHeatMax)), std::memory_order_relaxed);
    }
  }
  {  // (the written pages' epochs: WriteEpochs)
    const uint32_t a = physical >> 12, b = uint32_t((uint64_t(physical) + length - 1) >> 12);
    for (uint32_t pg = a; pg <= b; pg++) g_epochs[pg & (kEpochCells - 1)].fetch_add(1, std::memory_order_relaxed);
  }
  const uint64_t building = g_building.load(std::memory_order_acquire);
  const uint64_t floor = g_floor.load(std::memory_order_acquire);
  const uint32_t first = physical >> kPageShift;
  const uint32_t last = uint32_t(std::min<uint64_t>((uint64_t(physical) + length - 1) >> kPageShift, kPages - 1));
  const uint8_t* base = REX_KERNEL_MEMORY()->TranslatePhysical(0);
  for (uint32_t p = first; p <= last; p++) {
    g_armed[p >> 6].fetch_and(~(uint64_t(1) << (p & 63)), std::memory_order_seq_cst);
    // The latest frame before the one being built that read the page.
    const uint64_t l = g_last[p].load(std::memory_order_acquire), v = g_prev[p].load(std::memory_order_acquire);
    const uint64_t older = l && l - 1 < building ? l : v;
    const bool for_older = older && older - 1 >= floor && floor < building;
    // A draw of the frame being built that the GPU is done with (its fence was reached): the game
    // may reuse its memory from then on, and the draws after it read the new bytes.
    const uint64_t fenced = g_fenced[p].load(std::memory_order_acquire);
    const uint32_t fenced_draws = uint32_t(fenced & kDrawMask);
    const bool for_fenced = fenced_draws && (fenced >> kDrawBits) == building + 1;
    if (!for_older && !for_fenced) continue;  // recorded already, or a fill before the GPU got there
    SpinLock lock;
    bool have_older = false, have_fenced = false;  // saved earlier while this frame was built
    for (uint32_t s = g_head[p]; s != kNone; s = g_slots[s].next)
      if (g_slots[s].frame == building) have_older = true, have_fenced = have_fenced || g_slots[s].fenced >= fenced_draws;
    if (!(for_older && !have_older) && !(for_fenced && !have_fenced)) continue;  // those are the older bytes
    if (!g_free_count) {
      g_drops.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    const uint64_t count = g_fence_count.load(std::memory_order_acquire);
    uint32_t covered = (count >> kDrawBits) == building + 1 ? uint32_t(count & kDrawMask) : 0;
    if (for_fenced) covered = std::max(covered, fenced_draws);
    const uint32_t s = g_free[--g_free_count];
    g_slots[s] = {p, g_head[p], building, covered, true};
    std::memcpy(g_data.get() + size_t(s) * kPageSize, base + (size_t(p) << kPageShift), kPageSize);
    g_head[p] = s;
    g_saved[p].fetch_add(1, std::memory_order_release);
    g_held.fetch_add(1, std::memory_order_release);
    g_saves.fetch_add(1, std::memory_order_relaxed);
  }
  // Again after the state changed: a draw that read the generation between the bump at the entry
  // and the armed bits being cleared must not take it for current (capture.cpp, repeat draws).
  g_generation.fetch_add(1, std::memory_order_seq_cst);
  return {physical, length};  // unwatch only the pages written
}

void Init() {
  auto* mem = REX_KERNEL_MEMORY();
  if (!mem || !REXCVAR_GET(mgsv_native_draw_guard)) return;
  g_last = std::make_unique<std::atomic<uint64_t>[]>(kPages);
  g_prev = std::make_unique<std::atomic<uint64_t>[]>(kPages);
  g_saved = std::make_unique<std::atomic<uint8_t>[]>(kPages);
  g_fenced = std::make_unique<std::atomic<uint64_t>[]>(kPages);
  g_head = std::make_unique<uint32_t[]>(kPages);
  g_heat = std::make_unique<std::atomic<uint8_t>[]>(kPages);
  for (uint32_t p = 0; p < kPages; p++) {
    g_heat[p].store(0, std::memory_order_relaxed);
    g_last[p].store(0, std::memory_order_relaxed);
    g_prev[p].store(0, std::memory_order_relaxed);
    g_saved[p].store(0, std::memory_order_relaxed);
    g_fenced[p].store(0, std::memory_order_relaxed);
    g_head[p] = kNone;
  }
  g_armed = std::make_unique<std::atomic<uint64_t>[]>(kPages / 64);
  for (uint32_t w = 0; w < kPages / 64; w++) g_armed[w].store(0, std::memory_order_relaxed);
  g_queued = std::make_unique<uint64_t[]>(kPages / 64);
  std::fill_n(g_queued.get(), kPages / 64, uint64_t(0));
  g_queue.reserve(4096);
  g_slots = std::make_unique<Slot[]>(kSlots);
  g_data = std::make_unique<uint8_t[]>(size_t(kSlots) * kPageSize);
  g_free = std::make_unique<uint32_t[]>(kSlots);
  for (uint32_t s = 0; s < kSlots; s++) g_free[s] = kSlots - 1 - s;
  g_free_count = kSlots;
  mem->RegisterPhysicalMemoryInvalidationCallback(OnWrite, nullptr);
  g_ready = true;
  REXLOG_INFO("[native] draw guard on: queued draws' guest pages write-protected, {} MB for saved pages",
              (size_t(kSlots) * kPageSize) >> 20);
}

}  // namespace

uint64_t WriteEpochs(uint32_t physical, uint32_t size) {
  if (!size) return 0;
  const uint32_t a = physical >> 12, b = uint32_t((uint64_t(physical) + size - 1) >> 12);
  uint64_t h = 1469598103934665603ull;
  for (uint32_t pg = a; pg <= b; pg++)
    h = (h ^ g_epochs[pg & (kEpochCells - 1)].load(std::memory_order_relaxed)) * 1099511628211ull;
  return h;
}

bool Enabled() {
  std::call_once(g_init, Init);
  return g_ready;
}

bool Protected(uint32_t physical, uint32_t size) {
  if (!g_ready || !size || physical >= kPhysicalSize) return false;
  const uint32_t first = physical >> kPageShift;
  const uint32_t last = uint32_t(std::min<uint64_t>((uint64_t(physical) + size - 1) >> kPageShift, kPages - 1));
  if (first < kFirstPage) return false;
  for (uint32_t p = first; p <= last; p++)
    if (!((g_armed[p >> 6].load(std::memory_order_relaxed) >> (p & 63)) & 1)) return false;
  return true;
}

// Write-protects the pages [first, last] not armed yet; `mark` runs for each page first.
// `mark` stores the page's reader (seq_cst) before its armed bit is read here (seq_cst): Release
// clears the bit and then reads the readers, so one of the two sees the other (no page is left
// unprotected with a reader that Release did not see).
template <typename Mark>
void Arm(uint32_t first, uint32_t last, Mark mark) {
  uint32_t run = kNone;
  std::unique_lock<std::mutex> lock(g_arm_mutex, std::defer_lock);
  auto arm = [&](uint32_t end) {  // pages [run, end)
    REX_KERNEL_MEMORY()->EnablePhysicalMemoryAccessCallbacks(run << kPageShift, (end - run) << kPageShift, true, false);
    g_runs.fetch_add(1, std::memory_order_relaxed);
    run = kNone;
  };
  for (uint32_t p = first; p <= last; p++) {
    mark(p);
    const uint64_t bit = uint64_t(1) << (p & 63);
    if (g_armed[p >> 6].load(std::memory_order_seq_cst) & bit) {
      if (run != kNone) arm(p);
      continue;
    }
    if (!lock.owns_lock()) lock.lock();  // (a release in progress finishes first)
    // Armed before the SDK call: a write landing in between faults and clears it again.
    g_armed[p >> 6].fetch_or(bit, std::memory_order_seq_cst);
    if (const uint32_t heat = g_heat[p].load(std::memory_order_relaxed); heat >= kHotHeat) {
      g_heat[p].store(uint8_t(heat - 1), std::memory_order_relaxed);
      g_hot_armed.push_back(p);
    }
    if (run == kNone) run = p;
  }
  if (run != kNone) arm(last + 1);
}

// Render thread, frames below `floor` recorded: the hot pages armed for them are unprotected now,
// through the SDK's own write notification (its other watchers, the texture cache among them, see
// a write there; OnWrite runs for these pages as for a write by the game, and saves what a frame
// still to be recorded reads on the same system page).
void Release(uint64_t floor) {
  std::lock_guard<std::mutex> lock(g_arm_mutex);
  if (g_hot_armed.empty()) return;
  if (!REXCVAR_GET(mgsv_native_draw_guard_release)) {
    g_hot_armed.clear();
    return;
  }
  std::sort(g_hot_armed.begin(), g_hot_armed.end());
  g_hot_armed.erase(std::unique(g_hot_armed.begin(), g_hot_armed.end()), g_hot_armed.end());
  static std::vector<uint32_t> later, go;  // (render thread only, under the mutex)
  later.clear(), go.clear();
  // The notification unprotects whole system pages (16 KB on Apple: four of these pages, and one
  // of the views is a page off): a page goes only when none of the pages 3 either side of it is
  // read by a frame still to be recorded. Those would be saved as for a write (a copy each, and
  // their draws then read through the copies), which is what tripled the faults in the first try.
  auto pending = [floor](uint32_t p) {
    const uint32_t a = p >= kFirstPage + 3 ? p - 3 : kFirstPage, b = std::min(p + 3, kPages - 1);
    for (uint32_t q = a; q <= b; q++) {
      const uint64_t last = g_last[q].load(std::memory_order_seq_cst);
      const uint64_t fenced = g_fenced[q].load(std::memory_order_seq_cst) >> kDrawBits;
      if (last > floor || fenced > floor) return true;
    }
    return false;
  };
  for (uint32_t p : g_hot_armed) {
    if (pending(p)) {
      later.push_back(p);
      continue;
    }
    if (!(g_armed[p >> 6].load(std::memory_order_seq_cst) & (uint64_t(1) << (p & 63)))) continue;  // a write got there first
    // The armed bits of the whole neighbourhood go first; a draw that read one of them set (and
    // so did not arm) stored its frame before that, and is seen by the second look.
    const uint32_t a = p >= kFirstPage + 3 ? p - 3 : kFirstPage, b = std::min(p + 3, kPages - 1);
    uint32_t were = 0;
    for (uint32_t q = a; q <= b; q++) {
      const uint64_t bit = uint64_t(1) << (q & 63);
      if (g_armed[q >> 6].fetch_and(~bit, std::memory_order_seq_cst) & bit) were |= 1u << (q - a);
    }
    if (pending(p)) {  // stays protected
      for (uint32_t q = a; q <= b; q++)
        if (were & (1u << (q - a))) g_armed[q >> 6].fetch_or(uint64_t(1) << (q & 63), std::memory_order_seq_cst);
      later.push_back(p);
      continue;
    }
    go.push_back(p);
  }
  g_hot_armed.swap(later);
  auto* mem = REX_KERNEL_MEMORY();
  t_releasing = true;
  for (size_t i = 0; i < go.size();) {
    size_t j = i + 1;
    while (j < go.size() && go[j] == go[j - 1] + 1) j++;
    const uint32_t physical = go[i] << kPageShift, length = uint32_t(j - i) << kPageShift;
    // The three views of physical memory (the last one starts a page in).
    for (uint32_t view : {0xA0000000u + physical, 0xC0000000u + physical, 0xE0000000u + physical - 0x1000u})
      mem->TriggerPhysicalMemoryCallbacks(rex::thread::global_critical_region::AcquireDirect(), view, length, true, true);
    g_released.fetch_add(j - i, std::memory_order_relaxed);
    i = j;
  }
  t_releasing = false;
  // (OnWrite cleared the armed bits of every page of the system pages it was told about.)
}

void Use(uint32_t physical, uint32_t size, uint64_t frame) {
  if (!g_ready || !size || physical >= kPhysicalSize) return;
  const uint32_t first = std::max(physical >> kPageShift, kFirstPage);
  const uint32_t last = uint32_t(std::min<uint64_t>((uint64_t(physical) + size - 1) >> kPageShift, kPages - 1));
  const uint64_t tag = frame + 1;
  auto mark = [&](uint32_t p) {
    const uint64_t l = g_last[p].load(std::memory_order_relaxed);
    if (l != tag) {
      if (l < tag) g_prev[p].store(l, std::memory_order_release);
      g_last[p].store(tag, std::memory_order_seq_cst);
    }
  };
  if (!REXCVAR_GET(mgsv_native_draw_guard_defer)) {
    Arm(first, last, mark);
    return;
  }
  // Protected at the frame's swap (BeginFrame). Until then a write is the game filling the buffer
  // for these draws; a page an earlier frame still needs is protected since that frame's swap, and
  // one whose draws the GPU is done with since their fence (Fenced).
  for (uint32_t p = first; p <= last; p++) {
    mark(p);
    const uint64_t bit = uint64_t(1) << (p & 63);
    if ((g_armed[p >> 6].load(std::memory_order_seq_cst) & bit) || (g_queued[p >> 6] & bit)) continue;
    g_queued[p >> 6] |= bit;
    g_queue.push_back(p);
  }
}

void BeginFrame(uint64_t frame) {
  if (!g_ready) return;
  if (g_queue.empty()) {
    g_building.store(frame, std::memory_order_release);
    return;
  }
  std::sort(g_queue.begin(), g_queue.end());
  auto arm_runs = [] {
    for (size_t i = 0; i < g_queue.size();) {
      size_t j = i + 1;
      while (j < g_queue.size() && g_queue[j] == g_queue[j - 1] + 1) j++;
      Arm(g_queue[i], g_queue[j - 1], [](uint32_t) {});
      i = j;
    }
  };
  // Protected before the frame counts as finished: from the store on, a write by any game thread
  // faults and is saved. (Storing first left the frame's pages open while they were being
  // protected, ~60 SDK calls: a write then was not saved.)
  arm_runs();
  g_building.store(frame, std::memory_order_release);
  // A fill that landed in between un-protected its page (nothing to save: the frame was still
  // being built, as for any fill before the swap). Protected again; armed pages cost a bit test.
  arm_runs();
  for (const uint32_t p : g_queue) g_queued[p >> 6] &= ~(uint64_t(1) << (p & 63));
  g_queue.clear();
}

void Fenced(uint32_t physical, uint32_t size, uint64_t frame, uint32_t draw) {
  if (!g_ready || !size || physical >= kPhysicalSize || draw >= kDrawMask) return;
  if (frame != g_building.load(std::memory_order_acquire)) return;  // finished frames: Use covers them
  const uint32_t first = std::max(physical >> kPageShift, kFirstPage);
  const uint32_t last = uint32_t(std::min<uint64_t>((uint64_t(physical) + size - 1) >> kPageShift, kPages - 1));
  const uint64_t tag = (frame + 1) << kDrawBits | (draw + 1);
  Arm(first, last, [&](uint32_t p) {
    uint64_t seen = g_fenced[p].load(std::memory_order_relaxed);
    while (seen < tag && !g_fenced[p].compare_exchange_weak(seen, tag, std::memory_order_seq_cst)) {
    }
  });
  uint64_t seen = g_fence_count.load(std::memory_order_relaxed);
  while (seen < tag && !g_fence_count.compare_exchange_weak(seen, tag, std::memory_order_acq_rel)) {
  }
}

void Recorded(uint64_t frame) {
  if (!g_ready) return;
  const uint64_t floor = frame + 1;
  g_floor.store(floor, std::memory_order_release);
  Release(floor);
  if (!g_held.load(std::memory_order_acquire)) return;
  SpinLock lock;
  // A page saved while frame W was built serves frames below W, and W's fenced draws: once those
  // are recorded it goes.
  for (uint32_t s = 0; s < kSlots; s++) {
    Slot& slot = g_slots[s];
    if (!slot.used || slot.frame > floor || (slot.frame == floor && slot.fenced)) continue;
    uint32_t* link = &g_head[slot.page];
    while (*link != s) link = &g_slots[*link].next;
    *link = slot.next;
    slot.used = false;
    g_free[g_free_count++] = s;
    g_saved[slot.page].fetch_sub(1, std::memory_order_release);
    g_held.fetch_sub(1, std::memory_order_release);
  }
}

const uint8_t* View(uint32_t physical, uint32_t size, uint64_t frame, uint32_t draw, std::vector<uint8_t>& scratch,
                    bool* copied) {
  const uint8_t* live = REX_KERNEL_MEMORY()->TranslatePhysical(physical);
  if (copied) *copied = false;
  if (!live || !g_ready || !size || !g_held.load(std::memory_order_acquire) || physical >= kPhysicalSize) return live;
  const uint32_t first = physical >> kPageShift;
  const uint32_t last = uint32_t(std::min<uint64_t>((uint64_t(physical) + size - 1) >> kPageShift, kPages - 1));
  bool any = false;
  for (uint32_t p = first; p <= last && !any; p++) any = g_saved[p].load(std::memory_order_acquire) != 0;
  if (!any) return live;
  // Saved pages that apply to this draw are laid into scratch under the lock (slots recycle);
  // the rest of the range is copied from live memory afterwards, and only if any page applied.
  thread_local std::vector<std::pair<uint32_t, uint32_t>> live_runs;  // [lo, hi) offsets
  live_runs.clear();
  bool laid = false;
  {
    SpinLock lock;
    for (uint32_t p = first; p <= last; p++) {
      // The oldest page saved after this draw was done with (a later frame was being built, or
      // this one past the draw's fence): the bytes as the draw left them.
      uint32_t best = kNone;
      if (g_saved[p].load(std::memory_order_relaxed)) {
        auto later = [](const Slot& a, const Slot& b) { return a.frame != b.frame ? a.frame > b.frame : a.fenced > b.fenced; };
        for (uint32_t s = g_head[p]; s != kNone; s = g_slots[s].next) {
          const Slot& slot = g_slots[s];
          if ((slot.frame > frame || (slot.frame == frame && draw < slot.fenced)) && (best == kNone || later(g_slots[best], slot)))
            best = s;
        }
      }
      const uint64_t page_start = uint64_t(p) << kPageShift;
      const uint32_t lo = uint32_t(std::max<uint64_t>(page_start, physical) - physical);
      const uint32_t hi = uint32_t(std::min<uint64_t>(page_start + kPageSize, uint64_t(physical) + size) - physical);
      if (best == kNone) {
        if (!live_runs.empty() && live_runs.back().second == lo) live_runs.back().second = hi;
        else live_runs.push_back({lo, hi});
        continue;
      }
      if (!laid) {
        if (scratch.size() < size) scratch.resize(size);
        laid = true;
      }
      std::memcpy(scratch.data() + lo, g_data.get() + size_t(best) * kPageSize + (physical + lo - page_start), hi - lo);
    }
  }
  if (const uint64_t end = std::min<uint64_t>(uint64_t(last + 1) << kPageShift, uint64_t(physical) + size) - physical;
      end < size)
    live_runs.push_back({uint32_t(end), size});  // (past the guarded aperture)
  if (laid)
    for (const auto& [lo, hi] : live_runs) std::memcpy(scratch.data() + lo, live + lo, hi - lo);
  if (!laid) return live;
  g_views.fetch_add(1, std::memory_order_relaxed);
  if (copied) *copied = true;
  return scratch.data();
}

uint64_t FaultsTotal() { return g_faults_total.load(std::memory_order_relaxed); }
uint64_t Generation() { return g_generation.load(std::memory_order_seq_cst); }

Stats TakeStats() {
  Stats s;
  s.faults = g_faults.exchange(0, std::memory_order_relaxed);
  s.saved = g_saves.exchange(0, std::memory_order_relaxed);
  s.dropped = g_drops.exchange(0, std::memory_order_relaxed);
  s.views = g_views.exchange(0, std::memory_order_relaxed);
  s.armed_runs = g_runs.exchange(0, std::memory_order_relaxed);
  s.released = g_released.exchange(0, std::memory_order_relaxed);
  for (int i = 0; i < 6; i++) s.age[i] = g_fault_age[i].exchange(0, std::memory_order_relaxed);
  s.unarmed = g_fault_unarmed.exchange(0, std::memory_order_relaxed);
  s.held = g_held.load(std::memory_order_relaxed);
  return s;
}

}  // namespace mgsv::native::draw_guard
