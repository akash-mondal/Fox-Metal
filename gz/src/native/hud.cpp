// mgsv - performance HUD (see hud.h).
//
// The render thread adds up each presented frame; once a second the panel's text is rebuilt from
// those sums and from the system (process CPU time and energy, thermal state, battery, memory),
// and the same text is drawn until the next second: nothing flickers between frames.

#include "hud.h"

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#include <imgui.h>
#include <rex/cvar.h>

#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#if defined(__APPLE__)
extern "C" int mgsv_hud_thermal_state();          // hud_apple.mm
extern "C" int mgsv_hud_low_power();              // hud_apple.mm
extern "C" unsigned long long mgsv_hud_metal_bytes();  // hud_apple.mm
extern "C" int proc_pid_rusage(int pid, int flavor, rusage_info_t* buffer);  // libproc (no iOS header)
#if TARGET_OS_IPHONE
#include <os/proc.h>
extern "C" int mgsv_ios_battery(int* charging);  // ios_setup.mm
#endif
#endif

REXCVAR_DEFINE_INT32(mgsv_native_hud, 0, "MGSV",
                     "Performance HUD: 0 off, 1 compact (one line), 2 full (fps and frame times, CPU, GPU, heat, "
                     "battery, memory, caches, streaming)");
REXCVAR_DEFINE_INT32(mgsv_native_hud_corner, 0, "MGSV",
                     "Performance HUD position: 0 top left, 1 top right, 2 bottom right, 3 bottom left");

namespace mgsv::native::hud {
namespace {

using Clock = std::chrono::steady_clock;

// Render thread (OnFrame and Draw both run there).
struct Second {
  uint32_t frames = 0;
  double interval_sum = 0, interval_max = 0, record_sum = 0;
  uint32_t textures = 0, pipelines = 0, draws = 0;
} g_sec;
Clock::time_point g_since = Clock::now();
std::vector<Clock::time_point> g_hitches;  // the last minute's
double g_last_avg_ms = 0;

// Other threads.
std::atomic<uint64_t> g_gpu_us{0};
std::atomic<uint32_t> g_gpu_frames{0};
std::atomic<uint64_t> g_tex_bytes{0}, g_tex_budget{0}, g_buf_bytes{0}, g_buf_budget{0};
std::atomic<uint32_t> g_evicted{0};
std::atomic<uint64_t> g_copy_bytes{0};
std::atomic<uint32_t> g_copy_frames{0};

// One colored piece of a line.
struct Piece {
  std::string text;
  ImU32 color;
};
using Line = std::vector<Piece>;
std::vector<Line> g_lines;  // the panel's text until the next second

constexpr ImU32 kLabel = IM_COL32(170, 170, 170, 255);
constexpr ImU32 kValue = IM_COL32(255, 255, 255, 255);
constexpr ImU32 kGood = IM_COL32(120, 215, 120, 255);
constexpr ImU32 kWarm = IM_COL32(235, 205, 90, 255);
constexpr ImU32 kHot = IM_COL32(255, 150, 60, 255);
constexpr ImU32 kBad = IM_COL32(255, 95, 85, 255);

std::string Fmt(const char* f, double a) {
  char b[64];
  std::snprintf(b, sizeof(b), f, a);
  return b;
}
std::string Fmt2(const char* f, double a, double b2) {
  char b[96];
  std::snprintf(b, sizeof(b), f, a, b2);
  return b;
}
std::string Mb(uint64_t bytes) {
  const double mb = bytes / 1048576.0;
  return mb >= 1024 ? Fmt("%.1f GB", mb / 1024) : Fmt("%.0f MB", mb);
}

// Process CPU over the last second (cores busy), the fast-core share and the energy (watts) when
// the system reports them, and the memory jetsam counts.
struct System {
  double cores = 0;
  int pcore_pct = -1;
  double watts = -1;
  uint64_t footprint = 0;
};
System SampleSystem(double wall_s) {
  System s;
  static uint64_t last_cpu_us = 0;
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  const uint64_t cpu_us = uint64_t(ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) * 1000000ull +
                          uint64_t(ru.ru_utime.tv_usec + ru.ru_stime.tv_usec);
  if (last_cpu_us && wall_s > 0) s.cores = (cpu_us - last_cpu_us) / 1e6 / wall_s;
  last_cpu_us = cpu_us;
#if defined(__APPLE__)
  static rusage_info_v6 last{};
  static bool have_last = false;
  rusage_info_v6 ri{};
  if (proc_pid_rusage(getpid(), RUSAGE_INFO_V6, reinterpret_cast<rusage_info_t*>(&ri)) == 0) {
    s.footprint = ri.ri_phys_footprint;
    if (have_last && wall_s > 0) {
      const uint64_t t = (ri.ri_user_time + ri.ri_system_time) - (last.ri_user_time + last.ri_system_time);
      const uint64_t pt = (ri.ri_user_ptime + ri.ri_system_ptime) - (last.ri_user_ptime + last.ri_system_ptime);
      if (t) s.pcore_pct = int(100.0 * pt / t + 0.5);
      if (ri.ri_energy_nj > last.ri_energy_nj) s.watts = (ri.ri_energy_nj - last.ri_energy_nj) / 1e9 / wall_s;
    }
    last = ri;
    have_last = true;
  }
#endif
  return s;
}

void Rebuild(double wall_s) {
  const Second sec = g_sec;
  g_sec = {};
  const System sys = SampleSystem(wall_s);
  const double fps = sec.frames / wall_s;
  const double avg_ms = sec.frames ? sec.interval_sum / sec.frames : 0;
  const double record_ms = sec.frames ? sec.record_sum / sec.frames : 0;
  const uint32_t gpu_n = g_gpu_frames.exchange(0, std::memory_order_relaxed);
  const double gpu_ms = gpu_n ? g_gpu_us.exchange(0, std::memory_order_relaxed) / 1000.0 / gpu_n : 0;
  const auto now = Clock::now();
  g_hitches.erase(std::remove_if(g_hitches.begin(), g_hitches.end(),
                                 [&](Clock::time_point t) { return now - t > std::chrono::seconds(60); }),
                  g_hitches.end());
  const size_t hitches = g_hitches.size();
  static const long cpus = sysconf(_SC_NPROCESSORS_ONLN);

  int thermal = -1, low_power = 0;
  uint64_t metal = 0;
#if defined(__APPLE__)
  thermal = std::clamp(mgsv_hud_thermal_state(), 0, 3);
  low_power = mgsv_hud_low_power();
  metal = mgsv_hud_metal_bytes();
#endif
  static const char* kThermal[] = {"Nominal", "Fair", "Serious", "Critical"};  // iOS's own names
  static const ImU32 kThermalColor[] = {kGood, kWarm, kHot, kBad};

  g_last_avg_ms = avg_ms;
  g_lines.clear();
  if (Mode() == 1) {
    Line l{{Fmt("%.0f fps", fps), kValue}, {"  CPU ", kLabel}, {Fmt("%.1f", sys.cores), kValue}};
    if (gpu_ms > 0) l.push_back({"  GPU ", kLabel}), l.push_back({Fmt("%.1f ms", gpu_ms), kValue});
    if (thermal >= 0) l.push_back({"  ", kLabel}), l.push_back({kThermal[thermal], kThermalColor[thermal]});
#if defined(__APPLE__) && TARGET_OS_IPHONE
    int charging = 0;
    if (const int battery = mgsv_ios_battery(&charging); battery >= 0)
      l.push_back({Fmt("  %.0f%%", battery) + (charging ? "+" : ""), kValue});
#endif
    if (hitches) l.push_back({Fmt("  %.0f hitch", double(hitches)) + (hitches > 1 ? "es" : ""), kHot});
    g_lines.push_back(std::move(l));
    return;
  }

  // Frame pacing.
  g_lines.push_back({{Fmt("%.0f fps", fps), kValue},
                     {"   avg ", kLabel}, {Fmt("%.1f ms", avg_ms), kValue},
                     {"   worst ", kLabel}, {Fmt("%.0f ms", sec.interval_max), sec.interval_max > 50 ? kHot : kValue},
                     {"   hitches ", kLabel}, {Fmt("%.0f/min", double(hitches)), hitches ? kHot : kValue}});
  // CPU: cores busy over the last second, the share on the fast cores, energy when reported.
  {
    Line l{{"CPU ", kLabel}, {Fmt2("%.1f of %.0f cores", sys.cores, double(cpus)), kValue}};
    if (sys.pcore_pct >= 0) l.push_back({"   fast cores ", kLabel}), l.push_back({Fmt("%.0f%%", sys.pcore_pct), kValue});
    if (sys.watts >= 0) l.push_back({"   ", kLabel}), l.push_back({Fmt("%.2f W", sys.watts), kValue});
    g_lines.push_back(std::move(l));
  }
  // Per-frame work against the frame's time.
  {
    Line l{{"Render thread ", kLabel}, {Fmt("%.1f ms", record_ms), kValue}};
    if (gpu_ms > 0) l.push_back({"   GPU ", kLabel}), l.push_back({Fmt("%.1f ms", gpu_ms), kValue});
    if (avg_ms > 0) l.push_back({"   frame ", kLabel}), l.push_back({Fmt("%.1f ms", avg_ms), kValue});
    g_lines.push_back(std::move(l));
  }
  // Heat and power.
  {
    Line l;
    if (thermal >= 0) l.push_back({"Heat ", kLabel}), l.push_back({kThermal[thermal], kThermalColor[thermal]});
#if defined(__APPLE__) && TARGET_OS_IPHONE
    int charging = 0;
    if (const int battery = mgsv_ios_battery(&charging); battery >= 0) {
      l.push_back({l.empty() ? "Battery " : "   Battery ", kLabel});
      l.push_back({Fmt("%.0f%%", battery), battery <= 15 ? kHot : kValue});
      l.push_back({charging ? "  charging" : "  on battery", charging ? kWarm : kLabel});
    }
#endif
    if (low_power) l.push_back({"   Low Power Mode", kWarm});
    if (!l.empty()) g_lines.push_back(std::move(l));
  }
  // Memory: what jetsam counts, what iOS still gives the app, Metal's share.
  {
    Line l{{"Memory ", kLabel}, {Mb(sys.footprint), kValue}};
#if defined(__APPLE__) && TARGET_OS_IPHONE
    const uint64_t avail = os_proc_available_memory();
    l.push_back({"   left ", kLabel});
    l.push_back({Mb(avail), avail < (uint64_t(700) << 20) ? kHot : kValue});
#endif
    if (metal) l.push_back({"   Metal ", kLabel}), l.push_back({Mb(metal), kValue});
    if (sys.footprint) g_lines.push_back(std::move(l));
  }
  // Caches against their budgets, and evictions over the last minute.
  if (const uint64_t tb = g_tex_budget.load(std::memory_order_relaxed)) {
    static uint32_t evicted_then = g_evicted.load();
    static Clock::time_point evicted_since = now;
    static double evicted_rate = 0;
    if (now - evicted_since >= std::chrono::seconds(60)) {
      const uint32_t e = g_evicted.load(std::memory_order_relaxed);
      evicted_rate = e - evicted_then;
      evicted_then = e, evicted_since = now;
    }
    Line l{{"Caches ", kLabel}, {"textures ", kLabel},
           {Mb(g_tex_bytes.load(std::memory_order_relaxed)) + " / " + Mb(tb), kValue}};
    if (const uint64_t bb = g_buf_budget.load(std::memory_order_relaxed))
      l.push_back({"   buffers ", kLabel}),
          l.push_back({Mb(g_buf_bytes.load(std::memory_order_relaxed)) + " / " + Mb(bb), kValue});
    l.push_back({"   evicted ", kLabel});
    l.push_back({Fmt("%.0f/min", evicted_rate), evicted_rate > 0 ? kWarm : kValue});
    g_lines.push_back(std::move(l));
  }
  // Streaming: what the last second created.
  {
    Line l{{"Streaming ", kLabel}, {Fmt("%.0f textures/s", sec.textures / wall_s), kValue},
           {"   ", kLabel}, {Fmt("%.0f new shaders/s", sec.pipelines / wall_s), sec.pipelines ? kWarm : kValue},
           {"   ", kLabel}, {Fmt("%.0f draws", sec.frames ? double(sec.draws) / sec.frames : 0.0), kValue}};
    if (const uint32_t cf = g_copy_frames.load(std::memory_order_relaxed); cf && g_copy_bytes.load(std::memory_order_relaxed))
      l.push_back({"   copies ", kLabel}),
          l.push_back({Fmt("%.1f MB/frame", g_copy_bytes.load(std::memory_order_relaxed) / 1048576.0 / cf), kValue});
    g_lines.push_back(std::move(l));
  }
}

}  // namespace

int Mode() { return std::clamp(REXCVAR_GET(mgsv_native_hud), 0, 2); }

void OnFrame(double interval_ms, double record_ms, uint32_t textures, uint32_t pipelines, uint32_t draws) {
  if (!Mode() || interval_ms <= 0) return;
  g_sec.frames++;
  g_sec.interval_sum += interval_ms;
  g_sec.interval_max = std::max(g_sec.interval_max, interval_ms);
  g_sec.record_sum += record_ms;
  g_sec.textures += textures, g_sec.pipelines += pipelines, g_sec.draws += draws;
  // A hitch: 50 ms or more, and at least 1.5 frames of the last second's average.
  if (interval_ms >= std::max(50.0, 1.5 * g_last_avg_ms)) g_hitches.push_back(Clock::now());
}

void OnGpuFrame(double gpu_ms) {
  if (!Mode()) return;
  g_gpu_us.fetch_add(uint64_t(gpu_ms * 1000), std::memory_order_relaxed);
  g_gpu_frames.fetch_add(1, std::memory_order_relaxed);
}

void SetCaches(uint64_t texture_bytes, uint64_t texture_budget, uint64_t buffer_bytes, uint64_t buffer_budget,
               uint32_t textures_evicted) {
  g_tex_bytes.store(texture_bytes, std::memory_order_relaxed);
  g_tex_budget.store(texture_budget, std::memory_order_relaxed);
  g_buf_bytes.store(buffer_bytes, std::memory_order_relaxed);
  g_buf_budget.store(buffer_budget, std::memory_order_relaxed);
  g_evicted.store(textures_evicted, std::memory_order_relaxed);
}

void SetFenceCopies(uint64_t bytes, uint32_t frames) {
  g_copy_bytes.store(bytes, std::memory_order_relaxed);
  g_copy_frames.store(frames, std::memory_order_relaxed);
}

void Draw(ImDrawList* list, float w, float h, float scale, bool touch_overlay) {
  const int mode = Mode();
  if (!mode) return;
  const auto now = Clock::now();
  const double wall = std::chrono::duration<double>(now - g_since).count();
  if (wall >= 1.0 || g_lines.empty()) {
    if (wall >= 0.25) Rebuild(wall);  // (the first second's numbers come from a short window)
    g_since = now;
  }
  if (g_lines.empty()) return;

  ImFont* font = ImGui::GetFont();
#if defined(__APPLE__) && TARGET_OS_IPHONE
  const bool phone = true;
#else
  const bool phone = false;
#endif
  const float size = ImGui::GetFontSize() * (phone ? 0.58f : 0.85f);
  const float pad = 0.45f * size, line_h = size * 1.15f;
  float width = 0;
  for (const Line& l : g_lines) {
    float x = 0;
    for (const Piece& p : l) x += font->CalcTextSizeA(size, FLT_MAX, 0.0f, p.text.c_str()).x;
    width = std::max(width, x);
  }
  const float height = line_h * g_lines.size();
  // Inside the safe area (a camera cutout) like the fps counter, and clear of the touch controls:
  // the left buttons and d-pad reach ~0.51 h in from the left edge, the right ones ~0.17 h.
  const float inset_x = phone ? w * 0.06f : 8.0f * scale, inset_y = phone ? h * 0.03f : 8.0f * scale;
  const int corner = std::clamp(REXCVAR_GET(mgsv_native_hud_corner), 0, 3);
  const bool left = corner == 0 || corner == 3, top = corner <= 1;
  float x0 = left ? std::max(inset_x, touch_overlay ? h * 0.56f : 0.0f) + pad
                  : w - std::max(inset_x, touch_overlay ? h * (top ? 0.22f : 0.62f) : 0.0f) - pad - width;
  float y0 = top ? inset_y + pad : h - inset_y - pad - height;
  list->AddRectFilled(ImVec2(x0 - pad, y0 - pad), ImVec2(x0 + width + pad, y0 + height + pad), IM_COL32(0, 0, 0, 165),
                      0.35f * size);
  float y = y0;
  for (const Line& l : g_lines) {
    float x = x0;
    for (const Piece& p : l) {
      list->AddText(font, size, ImVec2(x, y), p.color, p.text.c_str());
      x += font->CalcTextSizeA(size, FLT_MAX, 0.0f, p.text.c_str()).x;
    }
    y += line_h;
  }
}

}  // namespace mgsv::native::hud
