// mgsv - frame-rate cap (--mgsv_fps_limit, the settings menu's 30 / 60 / unlimited choice).
//
// Paces the game's Direct3D Swap (sub_82E28A30, d3d_hooks.cpp) to the chosen rate: 30 = the
// Xbox 360's rate (the iPhone default), 60 = the Mac's target, 0 = uncapped. Frames are scheduled
// on a fixed grid (not "sleep since the last frame"), so short frames do not drift the cadence.
#include <rex/cvar.h>
#include <rex/logging.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <thread>

#include <TargetConditionals.h>
#if defined(__APPLE__) && TARGET_OS_IPHONE
#define MGSV_FPS_DEFAULT 30  // iPhone: the Xbox's rate (switchable to 60 in the settings menu)
#else
#define MGSV_FPS_DEFAULT 60  // Mac
#endif
REXCVAR_DEFINE_INT32(mgsv_fps_limit, MGSV_FPS_DEFAULT, "MGSV", "Frame-rate cap: 0 = uncapped, 30, 60 (or any rate)");

namespace mgsv {

namespace {
// Every 300 swaps: average rate, the longest frame and frames late by more than 2 ms.
void FrameStats(int32_t limit) {
  using clock = std::chrono::steady_clock;
  static clock::time_point window_start = clock::now(), last = clock::now();
  static uint32_t frames = 0, late = 0;
  static uint32_t hist[8] = {};  // <12, <15, <18, <21, <24, <27, <34, more (ms)
  static double worst_ms = 0;
  const auto now = clock::now();
  const double ms = std::chrono::duration<double, std::milli>(now - last).count();
  last = now;
  worst_ms = std::max(worst_ms, ms);
  if (ms > 1000.0 / (limit > 0 ? limit : 60) + 2.0) late++;  // (uncapped: against 60)
  hist[ms < 12 ? 0 : ms < 15 ? 1 : ms < 18 ? 2 : ms < 21 ? 3 : ms < 24 ? 4 : ms < 27 ? 5 : ms < 34 ? 6 : 7]++;
  if (++frames == 300) {
    const double secs = std::chrono::duration<double>(now - window_start).count();
    REXLOG_INFO("[fps] {:.1f} fps over 300 frames (cap {}), longest {:.1f} ms, {} late by more than 2 ms "
                "[<12 {} <15 {} <18 {} <21 {} <24 {} <27 {} <34 {} more {}]",
                frames / secs, limit, worst_ms, late, hist[0], hist[1], hist[2], hist[3], hist[4], hist[5], hist[6],
                hist[7]);
    window_start = now, frames = 0, late = 0, worst_ms = 0;
    std::fill(std::begin(hist), std::end(hist), 0u);
  }
}
}  // namespace

void PaceSwap() {
  using clock = std::chrono::steady_clock;
  struct AtEnd { ~AtEnd() { FrameStats(REXCVAR_GET(mgsv_fps_limit)); } } at_end;  // (cadence after pacing)
  static clock::time_point next{};
  static int32_t last_limit = -1;
  const int32_t limit = REXCVAR_GET(mgsv_fps_limit);
  const auto now = clock::now();
  if (limit <= 0) {
    last_limit = limit;
    return;
  }
  const auto period = std::chrono::nanoseconds(1000000000LL / limit);
  // A new rate, or more than a frame behind (a load): restart the grid at now.
  if (limit != last_limit || now - next > period) {
    next = now + period;
    last_limit = limit;
    return;
  }
  // Sleep to ~1 ms before the slot, then spin the rest (macOS sleeps overshoot by ~0.1-1 ms).
  if (next - now > std::chrono::milliseconds(1)) std::this_thread::sleep_until(next - std::chrono::milliseconds(1));
  while (clock::now() < next) std::this_thread::yield();
  next += period;
}

}  // namespace mgsv
