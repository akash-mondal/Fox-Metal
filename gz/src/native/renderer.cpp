// mgsv - native renderer: render thread, Plume device and the shadow window.

#include "renderer.h"

#include "backend.h"
#include "display_hdr.h"
#include "deferred_list.h"
#include "capture.h"
#include "frame.h"
#include "hud.h"
#include "menu.h"
#include "draw_guard.h"
#include "hud.h"
#include "controls.h"
#include "paths.h"
#include "shader_compiler.h"

#include <plume_render_interface.h>

#include <SDL3/SDL.h>
#include <CoreGraphics/CoreGraphics.h>

#include <rex/cvar.h>
#include <rex/input/mnk/mnk_input_driver.h>
#include <rex/ui/keybinds.h>
#include <rex/ui/sdl_virtual_key.h>
#include <rex/logging.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <unordered_map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "metal_shaders.h"
#include "thread_name.h"
#include <vector>
#include <TargetConditionals.h>
#include <pthread/qos.h>

REXCVAR_DEFINE_STRING(mgsv_native, "off", "MGSV", "Native renderer: off | shadow | on");
#if defined(__APPLE__) && TARGET_OS_IPHONE
#define MGSV_SLOW_GPU_MS_DEFAULT 80.0
#else
#define MGSV_SLOW_GPU_MS_DEFAULT 0.0
#endif
REXCVAR_DEFINE_DOUBLE(mgsv_native_slow_gpu_ms, MGSV_SLOW_GPU_MS_DEFAULT, "MGSV",
                      "Diagnostic: when the GPU frame averages over this (ms, over a 300-frame report), time the "
                      "next 60 frames pass by pass and log the table (at most three a run; 0: never)");
REXCVAR_DEFINE_BOOL(mgsv_native_vsync, false, "MGSV", "Native renderer: wait for vertical sync when presenting (off by default: uncapped)");
#if defined(__APPLE__) && TARGET_OS_IPHONE
extern "C" long long mgsv_ios_clear_metal_cache();  // ios_setup.mm; bytes removed
#endif
REXCVAR_DEFINE_BOOL(mgsv_native_exact_barriers, true, "MGSV",
                    "Native renderer: no TOP_OF_PIPE / BOTTOM_OF_PIPE next to other barrier stages (MoltenVK waits less)");
#define MGSV_LOAD_CLEARS_DEFAULT false
REXCVAR_DEFINE_BOOL(mgsv_native_record_thread, false, "MGSV",
                    "Native renderer: a second thread turns the frame's commands into the Vulkan command buffer "
                    "while the render thread prepares the next draws (deferred_list.h)");
REXCVAR_DECLARE(int32_t, mgsv_native_record_workers);
namespace plume {  // our Plume patch (Metal): each frame's on-screen time
extern std::mutex g_presentedMutex;
extern std::vector<double> g_presentedTimes;
extern std::vector<double> g_readyTimes;
extern std::atomic<bool> g_presentedLog;
}  // namespace plume
REXCVAR_DECLARE(int32_t, mgsv_fps_limit);
REXCVAR_DECLARE(bool, mgsv_native_metalfx_framegen);
REXCVAR_DECLARE(bool, mgsv_native_tv_look);
REXCVAR_DECLARE(bool, mgsv_native_hdr);
REXCVAR_DECLARE(double, mgsv_native_hdr_peak);
REXCVAR_DEFINE_BOOL(mgsv_native_metal_pacing, true, "MGSV",
                    "Metal with --mgsv_fps_limit: every frame stays on screen 1/limit s, on the display's refresh "
                    "grid (at 30 fps on a 120 Hz screen: 4 refreshes each, not 3 or 5)");
REXCVAR_DEFINE_INT32(mgsv_native_record_worker_cores, 0, "MGSV",
                     "Android, with record workers: the cores they run on. 0: the big cores, with the render "
                     "thread; 1: the little cores (leaves the big ones to the game's threads); 2: not pinned");
REXCVAR_DEFINE_INT32(mgsv_native_record_pad_ms, 0, "MGSV",
                     "Test: the render thread sleeps this long inside every frame's recording (does the frame "
                     "time follow the recording time? A/B it against 0)"); REXCVAR_DEFINE_BOOL(mgsv_native_early_fence, false, "MGSV",
                    "Test: tell the capture a frame's guest memory has been read as soon as the frame is "
                    "recorded, before its copy into the window is prepared (the guest GPU thread waits for "
                    "that at fences with --mgsv_native_fence_wait)");
 // backend.cpp
REXCVAR_DEFINE_BOOL(mgsv_native_load_clears, MGSV_LOAD_CLEARS_DEFAULT, "MGSV",
                    "Native renderer: a whole-target clear at the start of a render pass becomes its load op (tile "
                    "GPUs skip loading the old contents)");
REXCVAR_DEFINE_STRING(mgsv_native_ab, "", "MGSV",
                      "Native renderer benchmark: name=a|b flips cvar name between a and b every 60 frames, logs averages");
REXCVAR_DEFINE_BOOL(mgsv_native_flicker_catch, false, "MGSV",
                    "Native renderer: detect one-frame glitches (a frame unlike both neighbours), save them to "
                    "logs/flicker and log them");
REXCVAR_DEFINE_INT32(mgsv_native_flicker_min_blocks, 6, "MGSV",
                     "Native renderer: --mgsv_native_flicker_catch saves (up to 40) only glitches covering at "
                     "least this many 32-px blocks; smaller ones (often thin poles while driving) are only logged");
REXCVAR_DEFINE_BOOL(mgsv_native_replay, false, "MGSV",
                    "Native renderer: keep the last 90 presented frames; F8 writes them to logs/replay");
REXCVAR_DEFINE_BOOL(mgsv_native_fps, false, "MGSV", "Native renderer: on-screen frames-per-second counter");
#if defined(__APPLE__) && !TARGET_OS_IPHONE
// Fullscreen covers the whole screen, the camera housing's band at the top too: SDL's fullscreen
// without a Space of its own (a native full-screen Space keeps the band beside the notch black).
// Before SDL starts (it reads the hint when its video starts).
static const bool g_mac_fullscreen_hint = [] {
  SDL_SetHint(SDL_HINT_VIDEO_MAC_FULLSCREEN_SPACES, "0");
  return true;
}();
#endif
REXCVAR_DEFINE_BOOL(mgsv_fullscreen, false, "MGSV",
                    "Native renderer: borderless fullscreen window (F11 or Alt+Enter toggles; saved by the Esc menu)");
REXCVAR_DEFINE_BOOL(mgsv_native_ambient_bars, true, "MGSV",
                    "Phones: fill the bars around the 16:9 picture with a blurred, darkened copy of the frame "
                    "(false: black bars)");
REXCVAR_DEFINE_INT32(mgsv_native_ambient_brightness, 45, "MGSV",
                     "Phones: brightness of the --mgsv_native_ambient_bars fill, in percent of the frame's");
#if defined(__APPLE__) && TARGET_OS_IPHONE
#define MGSV_UPSCALER_DEFAULT 2  // GSR 1: sharp at about bilinear's cost (cooler than MetalFX Spatial)
#else
#define MGSV_UPSCALER_DEFAULT 1
#endif
REXCVAR_DEFINE_INT32(mgsv_native_upscaler, MGSV_UPSCALER_DEFAULT, "MGSV",
                     "The upscale of the finished frame to the size it is shown at: 0 bilinear, 1 MetalFX Spatial "
                     "(Apple), 2 Snapdragon Game Super Resolution 1 (GSR 1, Qualcomm). Live");
REXCVAR_DEFINE_BOOL(mgsv_native_metalfx, true, "MGSV",
                    "Metal (--mgsv_native_api=metal): upscale the picture to the screen with MetalFX's spatial "
                    "scaler instead of a bilinear stretch (up to 2x the rendered size)");
#define MGSV_WIDESCREEN_DEFAULT true
REXCVAR_DEFINE_BOOL(mgsv_widescreen, MGSV_WIDESCREEN_DEFAULT, "MGSV",
                    "Widescreen: the game's 16:9 aspect ratio is replaced by the screen's (a wider view, no "
                    "bars; the HUD laid out for the wider screen). Off: the Xbox's 16:9 picture. Read at start");
REXCVAR_DEFINE_DOUBLE(mgsv_widescreen_aspect, 0.0, "MGSV",
                      "Widescreen: the aspect ratio to use (0: the screen's own; at most 2.4)");
REXCVAR_DEFINE_BOOL(mgsv_native_frame_log, false, "MGSV",
                    "Native renderer: one line per presented frame in logs/frames.csv (frame pacing analysis)");
REXCVAR_DEFINE_BOOL(mgsv_native_hidden, false, "MGSV",
                    "Native renderer: keep every game window hidden (unattended test runs)");
#define MGSV_NATIVE_API_DEFAULT "metal"
REXCVAR_DEFINE_STRING(mgsv_native_api, MGSV_NATIVE_API_DEFAULT, "MGSV",
                      "Native renderer's graphics API: vulkan, or metal (Apple: Plume's Metal backend in place "
                      "of MoltenVK)");
REXCVAR_DEFINE_STRING(mgsv_native_device, "NVIDIA", "MGSV",
                      "Substring of the Vulkan device name the native renderer prefers");
REXCVAR_DEFINE_STRING(mgsv_native_spirv_dir, "", "MGSV",
                      "Directory of precompiled shaders (<vs|ps>_<hash>.spv); default derive/native/census1/spirv");
REXCVAR_DECLARE(bool, mgsv_native_compile);

namespace plume {
std::unique_ptr<RenderInterface> CreateVulkanInterface();  // SDL3 build: window comes later
std::unique_ptr<RenderInterface> CreateMetalInterface();
void SetVulkanPipelineCacheData(std::vector<uint8_t> data);  // our Plume patch
std::vector<uint8_t> GetVulkanPipelineCacheData(RenderDevice* device);
extern std::atomic<uint32_t> g_statRenderPasses, g_statBarriers;  // our Plume patch
#if defined(__APPLE__)
extern std::atomic<uint64_t> g_statPassLoadBytes, g_statPassStoreBytes;  // plume_metal.cpp
#endif
extern bool g_exactBarrierStages;
extern bool g_clearLoadOps;
extern std::atomic<uint32_t> g_statLoadClears, g_statClearsInPass, g_statClearsPartial;
extern bool g_colorInputAttachments;
}


static void PinToBigCores() {}
static void PinToCores(int) {}

namespace mgsv::native {
// The game's pause menu is open (its flags, as pc_controls.cpp's context poll reads them).
static bool PauseMenuOpen() {
  if (auto* mem = REX_KERNEL_MEMORY()) {
    const uint8_t* base = mem->TranslateVirtual<uint8_t*>(0);
    (void)base;
    return false;  // MGSV: pause-menu flags not mapped yet
  }
  return false;
}
namespace {

// MoltenVK compiles shaders with Metal fast math by default, which assumes no inf/NaN. The
// recompiled shaders rely on IEEE results (the radar's clamp(rsqrt(0)) * 0 = 0 became NaN: only
// the map's edges were drawn). Set before any Vulkan instance exists; an explicit setting wins.
const int g_mvk_precise_math = setenv("MVK_CONFIG_FAST_MATH_ENABLED", "0", 0);
// New pipelines arrive in bursts of hundreds when an area or cutscene loads; Metal compiles them
// with more threads this way (fewer frames shown from the hold, see mgsv_native_hold_lost_frames).
const int g_mvk_concurrent_compile = setenv("MVK_CONFIG_SHOULD_MAXIMIZE_CONCURRENT_COMPILATION", "1", 0);
#if TARGET_OS_IPHONE
// MGSV_IOS_CLEAR_METAL_CACHE=1 (test): start as on a first launch, to measure the compile storm and
// what the hold and the warm-up make of it. Metal's shader cache of this app is removed here,
// before anything can have opened it; the saved Vulkan pipeline cache is then not loaded either.
const long long g_metal_cache_cleared = std::getenv("MGSV_IOS_CLEAR_METAL_CACHE") ? mgsv_ios_clear_metal_cache() : -1;
#endif

// Render passes declare their colour attachments as input attachments: the backend's in-pass
// resolves read them by framebuffer fetch (FetchResolve). Before any Plume resource exists.
// MGSV_NATIVE_FETCH_RESOLVE=0 turns them off (resolves copy in passes of their own); on Android
// they are opt-in (=1) until checked on Adreno.
const bool g_plume_input_attachments = (plume::g_colorInputAttachments = [] {
  const char* e = std::getenv("MGSV_NATIVE_FETCH_RESOLVE");
  // iPhone: they strobed the whole screen white (A15 / MoltenVK); off as on Android.
#if (defined(__APPLE__) && TARGET_OS_IPHONE)
  return e && std::string(e) != "0";
#else
  return !e || std::string(e) != "0";
#endif
}());

// Frames queued for the render thread before Submit blocks the guest (like a full GPU ring). No
// frame is ever dropped: the game renders some textures once (static shadow-map caches, ...) and
// reuses them for many frames, so a dropped frame lost them for good.
constexpr size_t kMaxQueuedFrames = 4;  // MGSV: room for the command processor to reach a frame's swap (OrderByExecution)
// Two frames in flight + one being presented. Android lets an app hold only
// (images - minImageCount + 1) images before presenting (minImageCount is 3 on Adreno), so it needs
// more images or vkAcquireNextImageKHR blocks forever with frames still in flight.
constexpr uint32_t kSwapchainBuffers = 3;
// Android swap chains offer RGBA8 (not BGRA8) on most GPUs (Adreno, Mali).
constexpr plume::RenderFormat kSwapchainFormat = plume::RenderFormat::B8G8R8A8_UNORM;

// The player's position (SetPlayerPose), for captures and the track log.
struct PlayerPose {
  float x = 0, y = 0, z = 0, heading = 0;
  int context = 0;
  bool valid = false;
};

static std::atomic<uint64_t> g_dump_from_guest{0};  // (DumpFromGuestFrame)

class Renderer {
 public:
  static inline std::atomic<bool> key_replay_{false};  // F8, RequestReplay
  static inline std::atomic<bool> key_capture_{false};  // RequestCapture
  static inline std::atomic<PlayerPose> player_pose_{};  // SetPlayerPose

  // The command processor only fakes the GPU (--mgsv_native=on): it finishes a frame long before
  // this renderer replays it, and the fences after its swap tell the game that frame's memory is
  // free, so the game streams new textures and vertex data over memory a queued frame still has
  // to read (wrong textures flashing, spiky meshes). The guest's swaps are queued in order; the
  // command processor's swap N waits until the renderer has recorded guest swap N.
  void NoteGuestSwap(uint64_t frame_index) {
    std::lock_guard lock(swap_mutex_);
    guest_swaps_.push_back(frame_index);
    last_noted_ = frame_index;
    if (guest_swaps_.size() > 64) guest_swaps_.pop_front();
  }

  void WaitForGuestSwap() {
    FenceFlush();  // the swap is where the real GPU would have caught up at the latest
    uint64_t index;
    {
      std::lock_guard lock(swap_mutex_);
      if (guest_swaps_.empty()) return;
      index = guest_swaps_.front();
      guest_swaps_.pop_front();
    }
    auto start = std::chrono::steady_clock::now();
    bool waited = false, timed_out = false;
    {
      std::unique_lock lock(recorded_mutex_);
      if (recorded_through_ <= index) {
        waited = true;
        // Bounded: a renderer that stopped must not stall the guest's GPU for good.
        timed_out = !recorded_cv_.wait_for(lock, std::chrono::milliseconds(1000),
                                           [&] { return recorded_through_ > index; });
      }
    }
    auto& st = swap_wait_stats_;
    st.swaps++;
    if (waited) {
      st.waits++;
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      st.ms_sum += ms;
      st.ms_max = std::max(st.ms_max, ms);
    }
    if (timed_out) {
      st.timeouts++;
      size_t queued;
      {
        std::lock_guard lock(mutex_);
        queued = queue_.size();
      }
      static uint32_t logged = 0;
      if (logged++ < 20)
        REXLOG_INFO("[native] swap wait timed out: waiting for guest frame {}, recorded through {}, last noted {}, "
                    "{} queued, renderer state {} on frame {}",
                    index, recorded_through_, last_noted_.load(), queued, render_state_.load(), render_frame_.load());
    }
    if (st.swaps == 600) {
      REXLOG_INFO("[native] command processor waited for the renderer at {} of 600 swaps (avg {:.2f} max {:.2f} ms, "
                  "{} timeouts), guest frame {}",
                  st.waits, st.waits ? st.ms_sum / st.waits : 0.0, st.ms_max, st.timeouts, index);
      st = {};
    }
  }

  void Submit(FramePacket&& packet) {
    if (!started_.exchange(true)) thread_ = std::thread([this] { ThreadMain(); });
    {
      std::unique_lock lock(mutex_);
      space_cv_.wait(lock, [this] { return queue_.size() < kMaxQueuedFrames || failed_; });
      if (failed_) {  // no renderer: nothing will drain the queue
        dropped_++;
        Recycle(std::move(packet));
        return;
      }
      queue_.push_back(std::move(packet));
    }
    cv_.notify_one();
  }

  FramePacket TakeSpare() {
    std::lock_guard lock(mutex_);
    if (spare_.empty()) return FramePacket{};
    FramePacket p = std::move(spare_.back());
    spare_.pop_back();
    return p;
  }

 private:
  void Recycle(FramePacket&& p) {  // caller holds mutex_
    if (spare_.size() >= kMaxQueuedFrames + 2) return;
    p.Clear();
    spare_.push_back(std::move(p));
  }

  static bool MnkMode() { return rex::cvar::GetFlagByName("mnk_mode") == "true"; }


  // Settings menu input (menu.h queues it while the menu is open): the native window's mouse and
  // the navigation keys.
  // Mouse (and touch-made mouse) events are in window points; the menu is laid out in swap chain
  // pixels (iPhone: 2.9 pixels a point).
  static float PixelDensity(SDL_WindowID id) {
#if defined(__APPLE__) && TARGET_OS_IPHONE
    if (SDL_Window* w = SDL_GetWindowFromID(id)) return SDL_GetWindowPixelDensity(w);
#else
    (void)id;
#endif
    return 1.0f;
  }

  static void MenuInput(const SDL_Event* e) {
    switch (e->type) {
      // Controller: RB + Back (View) opens or closes the menu (in either order); while it is
      // open the D-pad moves, A activates and B closes.
      case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
      case SDL_EVENT_GAMEPAD_BUTTON_UP: {
        static bool rb = false, back = false;
        const bool down = e->type == SDL_EVENT_GAMEPAD_BUTTON_DOWN;
        const auto button = SDL_GamepadButton(e->gbutton.button);
        if (button == SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER || button == SDL_GAMEPAD_BUTTON_BACK) {
          bool& held = button == SDL_GAMEPAD_BUTTON_BACK ? back : rb;
          if (down && !held && (button == SDL_GAMEPAD_BUTTON_BACK ? rb : back)) menu::OnEscape();
          held = down;
          break;
        }
        if (!menu::IsOpen()) break;
        if (button == SDL_GAMEPAD_BUTTON_EAST) {
          if (down) menu::OnEscape();
          break;
        }
        menu::Key key;
        switch (button) {
          case SDL_GAMEPAD_BUTTON_DPAD_UP: key = menu::Key::kUp; break;
          case SDL_GAMEPAD_BUTTON_DPAD_DOWN: key = menu::Key::kDown; break;
          case SDL_GAMEPAD_BUTTON_DPAD_LEFT: key = menu::Key::kLeft; break;
          case SDL_GAMEPAD_BUTTON_DPAD_RIGHT: key = menu::Key::kRight; break;
          case SDL_GAMEPAD_BUTTON_SOUTH: key = menu::Key::kSpace; break;
          default: return;
        }
        menu::OnKey(key, down);
        break;
      }
      case SDL_EVENT_MOUSE_MOTION: {
        const float k = PixelDensity(e->motion.windowID);
        menu::OnMouseMove(e->motion.x * k, e->motion.y * k);
        break;
      }
      case SDL_EVENT_MOUSE_BUTTON_DOWN:
      case SDL_EVENT_MOUSE_BUTTON_UP: {
        // A tap arrives as button down / up with no motion before it: move the pointer there first.
        const float k = PixelDensity(e->button.windowID);
        menu::OnMouseMove(e->button.x * k, e->button.y * k);
        int b = e->button.button == SDL_BUTTON_LEFT ? 0 : e->button.button == SDL_BUTTON_RIGHT ? 1 : 2;
        menu::OnMouseButton(b, e->type == SDL_EVENT_MOUSE_BUTTON_DOWN);
        break;
      }
      case SDL_EVENT_MOUSE_WHEEL: menu::OnMouseWheel(e->wheel.y); break;
      case SDL_EVENT_KEY_DOWN:
      case SDL_EVENT_KEY_UP: {
        bool down = e->type == SDL_EVENT_KEY_DOWN;
        switch (e->key.scancode) {
          case SDL_SCANCODE_UP: menu::OnKey(menu::Key::kUp, down); break;
          case SDL_SCANCODE_DOWN: menu::OnKey(menu::Key::kDown, down); break;
          case SDL_SCANCODE_LEFT: menu::OnKey(menu::Key::kLeft, down); break;
          case SDL_SCANCODE_RIGHT: menu::OnKey(menu::Key::kRight, down); break;
          case SDL_SCANCODE_RETURN: menu::OnKey(menu::Key::kEnter, down); break;
          case SDL_SCANCODE_SPACE: menu::OnKey(menu::Key::kSpace, down); break;
          case SDL_SCANCODE_TAB: menu::OnKey(menu::Key::kTab, down); break;
          default: break;
        }
        break;
      }
      default: break;
    }
  }

#if !(defined(__APPLE__) && TARGET_OS_IPHONE)
  // Keyboard and mouse for the game (the SDK's mnk driver, --mnk_mode / --mnk_mouse) listen to the
  // SDK's own window, which "on" mode hides: the native window's keys, mouse and focus never
  // reached them (issue #2). Re-sent as the SDK window's events; not while the Esc menu is open.
  static inline SDL_WindowID sdk_window_id_ = 0;
  static inline SDL_WindowID native_window_id_ = 0;
  static inline std::atomic<bool> native_focused_{true};
  static inline bool esc_was_menu_ = false;  // event watch thread: this Esc press was the menu's
  static void ForwardToSdk(const SDL_Event* e) {
    if (!sdk_window_id_ || !native_window_id_) return;
    SDL_Event copy = *e;
    SDL_WindowID* id = nullptr;
    switch (e->type) {
      case SDL_EVENT_KEY_DOWN:
      case SDL_EVENT_KEY_UP:
        id = &copy.key.windowID;
        break;
      case SDL_EVENT_MOUSE_MOTION: id = &copy.motion.windowID; break;
      case SDL_EVENT_MOUSE_BUTTON_DOWN:
      case SDL_EVENT_MOUSE_BUTTON_UP: id = &copy.button.windowID; break;
      case SDL_EVENT_MOUSE_WHEEL: id = &copy.wheel.windowID; break;
      case SDL_EVENT_WINDOW_FOCUS_GAINED:
      case SDL_EVENT_WINDOW_FOCUS_LOST:
        if (e->window.windowID == native_window_id_) native_focused_ = e->type == SDL_EVENT_WINDOW_FOCUS_GAINED;
        id = &copy.window.windowID;
        break;
      default: return;
    }
    if (*id != native_window_id_) return;
    const bool focus = e->type == SDL_EVENT_WINDOW_FOCUS_GAINED || e->type == SDL_EVENT_WINDOW_FOCUS_LOST;
    // While the menu is open the game sees nothing (key-ups still go through: no stuck keys).
    if (!focus && menu::IsOpen() && e->type != SDL_EVENT_KEY_UP && e->type != SDL_EVENT_MOUSE_BUTTON_UP) return;
    // F1 (this menu) is never the game's; nor is the Esc that closed the menu (esc_was_menu_).
    if ((e->type == SDL_EVENT_KEY_DOWN || e->type == SDL_EVENT_KEY_UP) &&
        (e->key.scancode == SDL_SCANCODE_F1 || (e->key.scancode == SDL_SCANCODE_ESCAPE && esc_was_menu_)))
      return;
    *id = sdk_window_id_;
    SDL_PushEvent(&copy);
  }

  // --mnk_mouse: mouse look needs the pointer locked to the native window (the SDK locks its
  // hidden one). Released while the menu is open or the window is in the background.
  bool mouse_locked_ = false;
  static inline std::atomic<bool> mouse_lock_wanted_{false};
  void UpdateMouseLock() {
    if (!window_ || REXCVAR_GET(mgsv_native_hidden)) return;
    const bool want = rex::cvar::GetFlagByName("mnk_mode") == "true" &&
                      rex::cvar::GetFlagByName("mnk_mouse") == "true" && !menu::IsOpen() && native_focused_;
    if (want == mouse_locked_) return;
    mouse_locked_ = want;
    mouse_lock_wanted_ = want;
    SDL_RunOnMainThread(
        [](void* w) { SDL_SetWindowRelativeMouseMode(static_cast<SDL_Window*>(w), mouse_lock_wanted_.load()); },
        window_, false);
  }
#endif

  // Captures, replays, frame dumps and flicker sets pile up (each capture with its replay and dump
  // is ~0.5 GB): at start, only the newest two of each are kept (12-02, the phone's storage filled).
  // logs/clean_request (pushed to the phone, which cannot delete app files from the Mac): all of
  // them go, and the request with them.
  static void PruneDiagnostics() {
    std::error_code ec;
    if (std::filesystem::exists(LogPath("clean_request"), ec)) {
      for (const char* name : {"capture", "replay", "native_dump", "flicker", "wb"})
        std::filesystem::remove_all(LogPath(name), ec);
      std::filesystem::remove(LogPath("clean_request"), ec);
      return;
    }
    for (const char* name : {"capture", "replay", "native_dump"}) {
      std::vector<std::filesystem::path> entries;
      for (auto it = std::filesystem::directory_iterator(LogPath(name), ec); !ec && it != std::filesystem::directory_iterator();
           it.increment(ec))
        entries.push_back(it->path());
      std::sort(entries.begin(), entries.end());  // named by frame: oldest first
      for (size_t i = 0; i + 2 < entries.size(); i++) std::filesystem::remove_all(entries[i], ec);
    }
    // logs/flicker: files of up to 40 glitches, three frames each; the newest six sets stay.
    std::vector<std::filesystem::path> files;
    for (auto it = std::filesystem::directory_iterator(LogPath("flicker"), ec); !ec && it != std::filesystem::directory_iterator();
         it.increment(ec))
      files.push_back(it->path());
    std::sort(files.begin(), files.end());
    for (size_t i = 0; i + 36 < files.size(); i++) std::filesystem::remove(files[i], ec);
  }

  bool Init() {
    PruneDiagnostics();
    SDL_RunOnMainThread(
        [](void* self) {
          auto* r = static_cast<Renderer*>(self);
          // --mgsv_native=on: the emulated GPU presents nothing, so its window is hidden and
          // this one becomes the game window.
          bool on = REXCVAR_GET(mgsv_native) == "on";
          if (on) {
            int count = 0;
            if (SDL_Window** windows = SDL_GetWindows(&count)) {
              for (int i = 0; i < count; i++) SDL_HideWindow(windows[i]);
#if !(defined(__APPLE__) && TARGET_OS_IPHONE)
              if (count > 0) sdk_window_id_ = SDL_GetWindowID(windows[0]);
#endif
              SDL_free(windows);
            }
          }
#if   defined(__APPLE__) && TARGET_OS_IPHONE
          // iOS has one window (fullscreen): draw into the SDK's own, with a Metal view of our own
          // on top of whatever the SDK attached to it.
          {
            int count = 0;
            if (SDL_Window** windows = SDL_GetWindows(&count)) {
              if (count > 0) {
                r->window_ = windows[0];
                SDL_ShowWindow(r->window_);
              }
              SDL_free(windows);
            }
          }
#else
          // Plume uses Retina pixel dimensions on macOS. The Metal view must use the
          // same density, including after window resizes and fullscreen transitions.
          SDL_WindowFlags window_flags = SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE;
          window_flags |= SDL_WINDOW_HIGH_PIXEL_DENSITY;
          // MGSV_NATIVE_WINDOW_SIZE=WxH: the window's size (tests at a phone's screen size).
          int win_w = 1280, win_h = 720;
          if (const char* size = std::getenv("MGSV_NATIVE_WINDOW_SIZE"))
            if (std::sscanf(size, "%dx%d", &win_w, &win_h) != 2 || win_w < 320 || win_h < 180) win_w = 1280, win_h = 720;
          r->window_ = SDL_CreateWindow(on ? "MGSV Ground Zeroes" : "MGSV Ground Zeroes - native renderer (shadow)", win_w, win_h,
                                        window_flags |
                                            (REXCVAR_GET(mgsv_native_hidden) ? SDL_WINDOW_HIDDEN : 0));
          if (r->window_ && on) native_window_id_ = SDL_GetWindowID(r->window_);
#endif
          // Plume's Vulkan backend (MoltenVK) on macOS takes the NSWindow and a CAMetalLayer.
          if (r->window_) {
            r->metal_view_ = SDL_Metal_CreateView(r->window_);
#if TARGET_OS_IPHONE
            r->render_window_.window = SDL_GetPointerProperty(SDL_GetWindowProperties(r->window_),
                                                              SDL_PROP_WINDOW_UIKIT_WINDOW_POINTER, nullptr);
#else
            r->render_window_.window = SDL_GetPointerProperty(SDL_GetWindowProperties(r->window_),
                                                              SDL_PROP_WINDOW_COCOA_WINDOW_POINTER, nullptr);
#endif
            r->render_window_.view = r->metal_view_ ? SDL_Metal_GetLayer(r->metal_view_) : nullptr;
          }
          // F9 (dump the next frame) and F10 (screenshot; marks audio captures) from any of the
          // process's windows, like the Win32 timer poll. The watch runs where the SDK pumps events.
#if defined(__APPLE__) && TARGET_OS_IPHONE
          // Runs on the main thread inside the app delegate's callbacks: entering the background
          // returns only once the renderer stopped submitting (or after 1 s).
          SDL_AddEventWatch(
              [](void*, SDL_Event* e) {
                if (e->type == SDL_EVENT_WILL_ENTER_BACKGROUND) {
                  ios_drained_ = false;
                  ios_background_.store(true, std::memory_order_release);
                  for (int i = 0; i < 100 && !ios_drained_.load(std::memory_order_acquire); i++)
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                } else if (e->type == SDL_EVENT_DID_ENTER_FOREGROUND) {
                  ios_background_.store(false, std::memory_order_release);
                }
                return true;
              },
              nullptr);
#endif
          SDL_AddEventWatch(
              [](void*, SDL_Event* e) {
#if !(defined(__APPLE__) && TARGET_OS_IPHONE)
                // Controls menu waiting for a key: this one is the new binding (Esc cancels).
                if (controls::Capturing()) {
                  if (e->type == SDL_EVENT_KEY_DOWN && !e->key.repeat) {
                    if (e->key.scancode == SDL_SCANCODE_ESCAPE) controls::CancelCapture();
                    else controls::OnCaptureKey(rex::ui::VirtualKeyToString(rex::ui::TranslateSDLScancode(e->key.scancode)));
                    return true;
                  }
                  if (e->type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
                    const uint8_t b = e->button.button;
                    controls::OnCaptureKey(b == SDL_BUTTON_LEFT ? "LMB" : b == SDL_BUTTON_RIGHT ? "RMB" : b == SDL_BUTTON_MIDDLE ? "MMB" : "");
                    return true;
                  }
                  if (e->type == SDL_EVENT_MOUSE_WHEEL && e->wheel.y != 0) {
                    controls::OnCaptureKey(e->wheel.y > 0 ? "WheelUp" : "WheelDown");
                    return true;
                  }
                  if (e->type == SDL_EVENT_KEY_UP || e->type == SDL_EVENT_MOUSE_BUTTON_UP) return true;
                }
                if (e->type == SDL_EVENT_KEY_DOWN && e->key.scancode == SDL_SCANCODE_ESCAPE && !e->key.repeat)
                  esc_was_menu_ = menu::IsOpen() || !MnkMode();
#endif
                // ForwardToSdk re-pushes the native window's keys to the SDK's window and this watch
                // sees that copy too: handle the hotkeys once, or the toggles flip back in the same
                // frame (Alt+Enter / F11 never changed fullscreen on Linux and macOS).
#if !(defined(__APPLE__) && TARGET_OS_IPHONE)
                const bool forwarded_copy = sdk_window_id_ && native_window_id_ &&
                                            (e->type == SDL_EVENT_KEY_DOWN || e->type == SDL_EVENT_KEY_UP) &&
                                            e->key.windowID == sdk_window_id_;
#else
                const bool forwarded_copy = false;  // one window on the phones: nothing is forwarded
#endif
                if (e->type == SDL_EVENT_KEY_DOWN && !e->key.repeat && !forwarded_copy) {
                  // F8, or ` (the key left of 1: F8 needs Fn on Mac keyboards), which also dumps the
                  // frame's render targets (F9) with the replay.
                  if (e->key.scancode == SDL_SCANCODE_F8 || e->key.scancode == SDL_SCANCODE_GRAVE) key_replay_ = true;
                  if (e->key.scancode == SDL_SCANCODE_GRAVE) key_capture_ = true;
                  if (e->key.scancode == SDL_SCANCODE_F9 || e->key.scancode == SDL_SCANCODE_N) key_dump_ = true;
                  // M as well: no fn key needed on Mac laptops, and no pad button uses it (mnk_mode).
                  if (e->key.scancode == SDL_SCANCODE_F10 || e->key.scancode == SDL_SCANCODE_M) key_shot_ = true;
                  // F11 / Alt+Enter: fullscreen. Ctrl+F11: the diagnostic view modes.
                  if (e->key.scancode == SDL_SCANCODE_F11) {
                    if (e->key.mod & SDL_KMOD_CTRL) CycleDiagMode();
                    else menu::ToggleFullscreen();
                  }
                  if ((e->key.scancode == SDL_SCANCODE_RETURN || e->key.scancode == SDL_SCANCODE_KP_ENTER) &&
                      (e->key.mod & (SDL_KMOD_ALT | SDL_KMOD_GUI)))
                    menu::ToggleFullscreen();
                  // Mac: Ctrl+Cmd+F, the system's own fullscreen shortcut (F11 is Show Desktop there).
                  if (e->key.scancode == SDL_SCANCODE_F && (e->key.mod & SDL_KMOD_GUI) && (e->key.mod & SDL_KMOD_CTRL))
                    menu::ToggleFullscreen();
                  // Android's Back button arrives as AC_BACK: it opens the settings menu too.
                  // With keyboard+mouse (mnk_mode) Esc belongs to the game as on PC (pause, back) and F1
                  // opens this menu; Esc still closes it.
                  if (e->key.scancode == SDL_SCANCODE_F1 || e->key.scancode == SDL_SCANCODE_AC_BACK ||
                      (e->key.scancode == SDL_SCANCODE_ESCAPE && (menu::IsOpen() || !MnkMode())))
                    menu::OnEscape();
                }
                MenuInput(e);
#if !(defined(__APPLE__) && TARGET_OS_IPHONE)
                ForwardToSdk(e);
#endif
                return true;
              },
              nullptr);
        },
        this, true);
    if (!window_) {
      REXLOG_ERROR("[native] SDL_CreateWindow failed: {}", SDL_GetError());
      return false;
    }
    if (REXCVAR_GET(mgsv_native_api) == "metal") {
      g_metal = true;
      plume::g_colorInputAttachments = false;  // a Vulkan feature (in-pass resolves are off by default)
      interface_ = plume::CreateMetalInterface();
    } else
      interface_ = plume::CreateVulkanInterface();
    if (!interface_) {
      REXLOG_ERROR("[native] Plume {} interface creation failed", g_metal ? "Metal" : "Vulkan");
      return false;
    }
    std::string preferred;
    for (const auto& name : interface_->getDeviceNames()) {
      REXLOG_INFO("[native] Vulkan device: {}", name);
      if (preferred.empty() && name.find(REXCVAR_GET(mgsv_native_device)) != std::string::npos)
        preferred = name;
    }
    LoadPipelineCache();
    device_ = interface_->createDevice(preferred);
    if (!device_) {
      REXLOG_ERROR("[native] Plume device creation failed");
      return false;
    }
    REXLOG_INFO("[native] using {}", device_->getDescription().name);
    {
      const auto& caps = device_->getCapabilities();
      REXLOG_INFO("[native] device caps: geometry shader {}, descriptor indexing {}, scalar layout {}, "
                  "buffer device address {}, present wait {}",
                  caps.geometryShader, caps.descriptorIndexing, caps.scalarBlockLayout,
                  caps.bufferDeviceAddress, caps.presentWait);
    }
    queue_cmd_ = device_->createCommandQueue(plume::RenderCommandListType::DIRECT);
    // Init steps are logged: a cold first boot after a rebuild sometimes never got past here.
    REXLOG_INFO("[native] init: queue created, creating the swap chain");
    menu::LoadSettings();
    // Auto HDR: an RGBA16Float swap chain in extended linear sRGB (Metal only; read at start).
    hdr_ = REXCVAR_GET(mgsv_native_hdr) && REXCVAR_GET(mgsv_native_api) == "metal" && render_window_.view;
    if (hdr_) swap_format_ = plume::RenderFormat::R16G16B16A16_FLOAT;
    swapchain_ = queue_cmd_->createSwapChain(
        plume::RenderSwapChainDesc(
            render_window_,
            swap_format_, kSwapchainBuffers));
    if (hdr_ && !display_hdr::ConfigureLayer(render_window_.view, true)) {
      REXLOG_INFO("[native] Auto HDR: the layer cannot show extended dynamic range");
    }
    if (hdr_) REXLOG_INFO("[native] Auto HDR on: screen headroom {:.2f}x SDR white", display_hdr::Headroom());
    backend_.SetHudlessForHdr(hdr_);
    vsync_ = REXCVAR_GET(mgsv_native_vsync);
    swapchain_->setVsyncEnabled(vsync_);
    REXLOG_INFO("[native] init: swap chain created, resizing");
    swapchain_->resize();
    REXLOG_INFO("[native] init: swap chain {}x{}", swapchain_->getWidth(), swapchain_->getHeight());
    for (uint32_t i = 0; i < Backend::kFramesInFlight; i++) {
      for (int k = 0; k < 2; k++) {
        lists_[i][k] = queue_cmd_->createCommandList();
        present_lists_[i][k] = queue_cmd_->createCommandList();
        gen_lists_[i][k] = queue_cmd_->createCommandList();
      }
      gen_acquires_[i] = device_->createCommandSemaphore();
      fences_[i] = device_->createCommandFence();
      acquires_[i] = device_->createCommandSemaphore();
      gpu_times_[i] = device_->createQueryPool(2);
    }
    CreateFramebuffers();
    REXLOG_INFO("[native] init: framebuffers created, backend init");
    backend_ok_ = backend_.Init(device_.get());
    REXLOG_INFO("[native] init: done");
    if (!backend_ok_) REXLOG_ERROR("[native] backend init failed; showing clear color only");
    return true;
  }


  void CreateFramebuffers() {
    framebuffers_.clear();
    if (swapchain_->isEmpty()) return;  // no images (surface lost or zero size)
    for (uint32_t i = 0; i < swapchain_->getTextureCount(); i++) {
      const plume::RenderTexture* color = swapchain_->getTexture(i);
      plume::RenderFramebufferDesc desc;
      desc.colorAttachments = &color;
      desc.colorAttachmentsCount = 1;
      framebuffers_.push_back(device_->createFramebuffer(desc));
    }
    while (release_.size() < swapchain_->getTextureCount())
      release_.push_back(device_->createCommandSemaphore());
  }

  // Vulkan pipeline cache, persisted next to the exe so pipelines compiled once load in about a
  // millisecond on later runs. Saved periodically (the game exits without unwinding).
  std::filesystem::path PipelineCachePath() { return ExeDir() / "shader_cache" / "vk_pipelines.bin"; }

  void LoadPipelineCache() {
#if defined(__APPLE__) && TARGET_OS_IPHONE
    if (g_metal_cache_cleared >= 0) {  // MGSV_IOS_CLEAR_METAL_CACHE
      REXLOG_INFO("[native] MGSV_IOS_CLEAR_METAL_CACHE: Metal's shader cache removed ({} KB), the saved pipeline "
                  "cache is not loaded",
                  g_metal_cache_cleared >> 10);
      return;
    }
#endif
    if (g_metal) return;  // Metal keeps its own shader cache
    std::vector<uint8_t> data;
    if (FILE* f = std::fopen(PipelineCachePath().string().c_str(), "rb")) {
      std::fseek(f, 0, SEEK_END);
      data.resize(size_t(std::max(0L, std::ftell(f))));
      std::fseek(f, 0, SEEK_SET);
      if (std::fread(data.data(), 1, data.size(), f) != data.size()) data.clear();
      std::fclose(f);
    }
    REXLOG_INFO("[native] pipeline cache: {} KB loaded", data.size() / 1024);
    plume::SetVulkanPipelineCacheData(std::move(data));
  }

  void MaybeSavePipelineCache(uint32_t new_pipelines) {
    if (g_metal) return;
    pipelines_since_save_ += new_pipelines;
    auto now = std::chrono::steady_clock::now();
    if (!pipelines_since_save_ || now - last_cache_save_ < std::chrono::seconds(20)) return;
    last_cache_save_ = now;
    pipelines_since_save_ = 0;
    // Both the get (vkGetPipelineCacheData copies the whole cache: ~9 ms for 17 MB, a render-thread
    // stall every 20 s while new pipelines appear) and the write (~33 MB on the busy E: disk took
    // ~2 s) run on a background thread. The pipeline cache is internally synchronized: the compile
    // workers already create pipelines against it from several threads at once.
    if (cache_writing_.exchange(true)) return;  // the previous save is still being written
    std::thread([this] {
      auto get_start = std::chrono::steady_clock::now();
      std::vector<uint8_t> data = plume::GetVulkanPipelineCacheData(device_.get());
      double get_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - get_start).count();
      if (data.empty()) {
        cache_writing_ = false;
        return;
      }
      auto start = std::chrono::steady_clock::now();
      std::error_code ec;
      std::filesystem::create_directories(PipelineCachePath().parent_path(), ec);
      auto tmp = PipelineCachePath();
      tmp += ".tmp";
      if (FILE* f = std::fopen(tmp.string().c_str(), "wb")) {
        bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
        std::fclose(f);
        if (ok) std::filesystem::rename(tmp, PipelineCachePath(), ec);
      }
      REXLOG_INFO("[native] pipeline cache saved: {} KB (get {:.0f} ms, write {:.0f} ms)", data.size() / 1024, get_ms,
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
      cache_writing_ = false;
    }).detach();
  }
  std::atomic<bool> cache_writing_{false};

  // Waits for the slot's previous frame and recycles what it left behind.
  void Retire(uint32_t slot) {
    if (!in_flight_[slot]) return;
    queue_cmd_->waitForCommandFence(fences_[slot].get());
    in_flight_[slot] = false;
    if (shot_pending_[slot].first >= 0) {
      WriteShot(uint64_t(shot_pending_[slot].first), shot_pending_[slot].second, shot_readbacks_[slot].get());
      shot_pending_[slot].first = -1;
    }
    if (gpu_times_[slot] && gpu_timed_[slot]) {
      // GPU time of the slot's frame (first to last command of its main list) and the GPU idle
      // gap since the previous frame ended.
      gpu_times_[slot]->queryResults();
      const uint64_t* t = gpu_times_[slot]->getResults();
      if (t[1] > t[0] && t[1] - t[0] < 1000000000ull) {
        timing_.gpu_frame_sum += (t[1] - t[0]) / 1e6;
        hud::OnGpuFrame((t[1] - t[0]) / 1e6);
        if (last_gpu_end_ && t[0] > last_gpu_end_ && t[0] - last_gpu_end_ < 1000000000ull)
          timing_.gpu_gap_sum += (t[0] - last_gpu_end_) / 1e6;
        timing_.gpu_frames++;
        last_gpu_end_ = t[1];
        if (ab_slot_phase_[slot] >= 0) ab_[ab_slot_phase_[slot]].gpu += (t[1] - t[0]) / 1e6, ab_[ab_slot_phase_[slot]].gpu_n++;
      }
    }
    if (backend_ok_) backend_.FrameComplete(slot);
    FlickerAnalyze(slot);
  }

  // --mgsv_native_flicker_catch: every presented frame is copied to a per-slot readback buffer;
  // once its fence passed, a 160x90 luminance grid is compared with the frames before and after.
  // Frame n-1 is a one-frame glitch where it differs strongly from both neighbours while n-2 and n
  // agree (a triangle or plane that exists for one frame; camera motion does not revert). Frames
  // n-2, n-1 and n go to logs/flicker as PPM.
  void FlickerCapture(uint32_t slot, uint64_t index, uint32_t front_descriptor, uint32_t w, uint32_t h) {
    if (!flick_tex_) {
      flick_tex_ = device_->createTexture(
          plume::RenderTextureDesc::ColorTarget(kShotW, kShotH, plume::RenderFormat::R8G8B8A8_UNORM));
      const plume::RenderTexture* color = flick_tex_.get();
      plume::RenderFramebufferDesc fb;
      fb.colorAttachments = &color;
      fb.colorAttachmentsCount = 1;
      flick_fb_ = device_->createFramebuffer(fb);
      for (auto& rb : flick_rb_)
        rb = device_->createBuffer(plume::RenderBufferDesc::ReadbackBuffer(uint64_t(kShotW) * kShotH * 4));
    }
    list_->barriers(plume::RenderBarrierStage::GRAPHICS,
                    plume::RenderTextureBarrier(flick_tex_.get(), plume::RenderTextureLayout::COLOR_WRITE));
    list_->setFramebuffer(flick_fb_.get());
    list_->setViewports(plume::RenderViewport(0, 0, float(kShotW), float(kShotH)));
    list_->setScissors(plume::RenderRect(0, 0, int32_t(kShotW), int32_t(kShotH)));
    backend_.Blit(list_, front_descriptor, plume::RenderFormat::R8G8B8A8_UNORM);
    list_->barriers(plume::RenderBarrierStage::COPY,
                    plume::RenderTextureBarrier(flick_tex_.get(), plume::RenderTextureLayout::COPY_SOURCE));
    list_->copyTextureRegion(plume::RenderTextureCopyLocation::PlacedFootprint(
                                 flick_rb_[slot].get(), plume::RenderFormat::R8G8B8A8_UNORM, kShotW, kShotH, 1, kShotW),
                             plume::RenderTextureCopyLocation::Subresource(flick_tex_.get()));
    list_->barriers(plume::RenderBarrierStage::GRAPHICS,
                    plume::RenderTextureBarrier(swap_target_, plume::RenderTextureLayout::COLOR_WRITE));
    list_->setFramebuffer(framebuffers_[swap_image_].get());
    list_->setViewports(plume::RenderViewport(0, 0, float(w), float(h)));
    list_->setScissors(plume::RenderRect(0, 0, int32_t(w), int32_t(h)));
    flick_index_[slot] = index;
    flick_pending_[slot] = true;
  }

  void FlickerAnalyze(uint32_t slot) {
    if (!flick_pending_[slot]) return;
    flick_pending_[slot] = false;
    constexpr uint32_t kGw = 160, kGh = 90, kStep = kShotW / kGw;
    const uint8_t* px = static_cast<const uint8_t*>(flick_rb_[slot]->map());
    std::vector<uint8_t> grid(kGw * kGh), rgb(size_t(kShotW) * kShotH * 3);
    for (uint32_t y = 0; y < kGh; y++)
      for (uint32_t x = 0; x < kGw; x++) {
        const uint8_t* p = px + 4 * ((y * kStep + kStep / 2) * kShotW + x * kStep + kStep / 2);
        grid[y * kGw + x] = uint8_t((p[0] * 3 + p[1] * 6 + p[2]) / 10);
      }
    for (uint32_t i = 0; i < kShotW * kShotH; i++) std::memcpy(&rgb[3 * i], px + 4 * i, 3);
    flick_rb_[slot]->unmap();
    uint64_t index = flick_index_[slot];
    if (record_left_) {
      record_left_--;
      if (FILE* f = std::fopen(fmt::format("{}/frame_{:06}.ppm", LogPath("record"), index).c_str(), "wb")) {
        std::fprintf(f, "P6\n%u %u\n255\n", kShotW, kShotH);
        std::fwrite(rgb.data(), 1, rgb.size(), f);
        std::fclose(f);
      }
    }
    // History of the last two frames (grid + image), consecutive guest frames only.
    if (REXCVAR_GET(mgsv_native_flicker_catch) && flick_hist_n_ == 2 && index == flick_hist_index_[1] + 1 && flick_hist_index_[1] == flick_hist_index_[0] + 1) {
      const auto &g0 = flick_hist_grid_[0], &g1 = flick_hist_grid_[1];
      // Odd points: frame n-1 differs strongly from both neighbours, which agree. another title's dither
      // and fades scatter single odd points every frame; a glitch fills whole 4x4-point (32 px)
      // blocks. At least 6 blocks at least half odd.
      constexpr uint32_t kBw = kGw / 4, kBh = (kGh + 3) / 4;
      uint32_t block_odd[kBw * kBh] = {};
      for (uint32_t y = 0; y < kGh; y++)
        for (uint32_t x = 0; x < kGw; x++) {
          uint32_t i = y * kGw + x;
          int a = g0[i], b = g1[i], c = grid[i];
          if (std::abs(b - a) > 40 && std::abs(b - c) > 40 && std::abs(a - c) < 16) block_odd[(y / 4) * kBw + x / 4]++;
        }
      uint32_t odd = 0, x0 = kGw, y0 = kGh, x1 = 0, y1 = 0;
      for (uint32_t by = 0; by < kBh; by++)
        for (uint32_t bx = 0; bx < kBw; bx++)
          if (block_odd[by * kBw + bx] >= 8) {
            odd++;
            x0 = std::min(x0, bx * 4), y0 = std::min(y0, by * 4), x1 = std::max(x1, bx * 4 + 3), y1 = std::max(y1, by * 4 + 3);
          }
      if (odd >= 6) {
        flick_count_++;
        const bool save = odd >= uint32_t(std::max(1, REXCVAR_GET(mgsv_native_flicker_min_blocks))) && flick_saved_ < 40;
        if (save) flick_saved_++;
        REXLOG_INFO("[native] flicker #{}: guest frame {} differs from both neighbours in {} of {} 32-px "
                    "blocks (box {},{}-{},{} of 160x90){}",
                    flick_count_, flick_hist_index_[1], odd, kBw * kBh, x0, y0, x1, y1,
                    save ? "; frames saved to logs/flicker" : "");
        if (save) {
          std::error_code ec;
          std::string dir = LogPath("flicker");
          std::filesystem::create_directories(dir, ec);
          auto write = [&](const std::vector<uint8_t>& img, uint64_t at, const char* tag) {
            if (FILE* f = std::fopen(fmt::format("{}/flicker_{:06}_{}.ppm", dir, at, tag).c_str(), "wb")) {
              std::fprintf(f, "P6\n%u %u\n255\n", kShotW, kShotH);
              std::fwrite(img.data(), 1, img.size(), f);
              std::fclose(f);
            }
          };
          write(flick_hist_rgb_[0], flick_hist_index_[0], "a_before");
          write(flick_hist_rgb_[1], flick_hist_index_[1], "b_glitch");
          write(rgb, index, "c_after");
          auto notes = [&](const std::vector<Backend::DrawNote>& list, uint64_t at, const char* tag) {
            std::ofstream out(fmt::format("{}/flicker_{:06}_{}.txt", dir, at, tag));
            uint32_t k = 0;
            for (const auto& n : list)
              out << fmt::format("{:4} vs {:016X} ps {:016X} rt {:08X} ds {:08X} vb {:08X}+{:X}/{} ib {:08X} "
                                 "start {} count {} prim {} bv {} tex {:08X} {:08X} {:08X} {:08X} dh {:016X} eb {:03X}/{}/p{} pc {:016X}{}{}{}{}{}\n",
                                 k++, n.vs, n.ps, n.rt0, n.depth, n.vb, n.vb_size, n.stride, n.ib, n.start, n.count,
                                 n.prim, n.base_vertex, n.tex[0], n.tex[1], n.tex[2], n.tex[3], n.data,
                                 n.edram & 0xFFF, (n.edram >> 12) & 0xF, n.edram >> 16, n.ps_hash_consts, n.ps_consts,
                                 n.copied ? " COPY" : "", n.rewritten ? " REWRITTEN" : "", n.skipped ? " SKIPPED" : "",
                                 n.uploads ? fmt::format(" UPLOADS {}", n.uploads) : "")
                  << fmt::format("     vsc {:.6g}\n", fmt::join(n.vsc, " "));
          };
          notes(flick_hist_notes_[0], flick_hist_index_[0], "a_before");
          notes(flick_hist_notes_[1], flick_hist_index_[1], "b_glitch");
          notes(flick_notes_[slot], index, "c_after");
        }
      }
    }
    if (REXCVAR_GET(mgsv_native_replay)) {
      if (replay_.size() >= kReplayFrames) replay_.pop_front();
      replay_.push_back({index, rgb, flick_stats_[slot]});
    }
    if (flick_hist_n_ < 2) flick_hist_n_++;
    else {
      std::swap(flick_hist_grid_[0], flick_hist_grid_[1]);
      std::swap(flick_hist_rgb_[0], flick_hist_rgb_[1]);
      std::swap(flick_hist_notes_[0], flick_hist_notes_[1]);
      flick_hist_index_[0] = flick_hist_index_[1];
    }
    flick_hist_grid_[flick_hist_n_ - 1] = std::move(grid);
    flick_hist_rgb_[flick_hist_n_ - 1] = std::move(rgb);
    flick_hist_index_[flick_hist_n_ - 1] = index;
    flick_hist_notes_[flick_hist_n_ - 1] = std::move(flick_notes_[slot]);
  }

  // F8 (--mgsv_native_replay): the last kReplayFrames presented frames, written on a worker
  // thread to logs/replay/<frame>/ as PPM with each frame's counters in frames.txt.
  void WriteReplay(uint64_t now) {
    if (!REXCVAR_GET(mgsv_native_replay)) {
      REXLOG_INFO("[native] F8: replay is off (--mgsv_native_replay=true)");
      return;
    }
    std::string dir = fmt::format("{}/{:06}", LogPath("replay"), now);
    REXLOG_INFO("[native] F8: writing the last {} frames to {}", replay_.size(), dir);
    menu::SetNotice(fmt::format("Replay saved: the last {} frames", replay_.size()), 3.0);
    std::thread([frames = std::move(replay_), dir] {
      std::error_code ec;
      std::filesystem::create_directories(dir, ec);
      std::ofstream list(dir + "/frames.txt");
      for (const auto& r : frames) {
        list << fmt::format("frame_{:06}.ppm: {}\n", r.index, r.stats);
        if (FILE* f = std::fopen(fmt::format("{}/frame_{:06}.ppm", dir, r.index).c_str(), "wb")) {
          std::fprintf(f, "P6\n%u %u\n255\n", kShotW, kShotH);
          std::fwrite(r.rgb.data(), 1, r.rgb.size(), f);
          std::fclose(f);
        }
      }
    }).detach();
    replay_.clear();
  }

  // Queue submissions and presents on a thread of their own: MoltenVK encodes the whole Metal
  // command buffer inside vkQueueSubmit (~3.5 ms per 1,000 draws on the M1), which then overlaps
  // the recording of the next frame instead of following it. Jobs run in order; the swap chain's
  // acquire (render thread) and present (here) are serialized by present_mutex_.
  class Submitter {
   public:
    void Push(std::function<void()> job) {
      std::lock_guard lock(mutex_);
      if (!started_) {
        started_ = true;
        std::thread([this] { Run(); }).detach();
      }
      jobs_.push_back(std::move(job));
      cv_.notify_all();
    }
    void Drain() {
      std::unique_lock lock(mutex_);
      cv_.wait(lock, [this] { return jobs_.empty() && !busy_; });
    }

    std::atomic<uint64_t> busy_us{0};  // time spent in jobs (MoltenVK encode + present), for the stats line

   private:
    void Run() {
      NameThread("mgsv-submit");
      PinToBigCores();
      pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);  // keep it on the performance cores
      for (;;) {
        std::function<void()> job;
        {
          std::unique_lock lock(mutex_);
          cv_.wait(lock, [this] { return !jobs_.empty(); });
          job = std::move(jobs_.front());
          jobs_.pop_front();
          busy_ = true;
        }
        auto t0 = std::chrono::steady_clock::now();
        job();
        busy_us += uint64_t(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        {
          std::lock_guard lock(mutex_);
          busy_ = false;
        }
        cv_.notify_all();
      }
    }
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> jobs_;
    bool started_ = false, busy_ = false;
  } submitter_;
  std::mutex present_mutex_;

  // mgsv_fullscreen (menu, F11, Alt+Enter, mgsv_settings.ini) -> the window. Desktop only: phones
  // are always fullscreen. The swap chain follows through needsResize.
  bool fullscreen_applied_ = false;
  void ApplyFullscreen() {
#if !(defined(__APPLE__) && TARGET_OS_IPHONE)
    const bool want = REXCVAR_GET(mgsv_fullscreen);
    if (want == fullscreen_applied_ || REXCVAR_GET(mgsv_native_hidden) || !window_) return;
    fullscreen_applied_ = want;
    REXLOG_INFO("[native] fullscreen {}", want ? "on" : "off");
    SDL_RunOnMainThread(
        [](void* w) {
          auto* win = static_cast<SDL_Window*>(w);
          const bool on = REXCVAR_GET(mgsv_fullscreen);
          SDL_SetWindowFullscreenMode(win, nullptr);  // borderless at the desktop resolution
          SDL_SetWindowFullscreen(win, on);
        },
        window_, false);
#endif
  }

  void RetireAll() {
    submitter_.Drain();
    for (uint32_t i = 0; i < Backend::kFramesInFlight; i++) Retire((slot_ + i) % Backend::kFramesInFlight);
  }

  bool PrepareSwapchain() {
    ApplyFullscreen();
#if !(defined(__APPLE__) && TARGET_OS_IPHONE)
    UpdateMouseLock();
#endif
    if (vsync_ != REXCVAR_GET(mgsv_native_vsync)) {  // switched from the menu
      vsync_ = REXCVAR_GET(mgsv_native_vsync);
      submitter_.Drain();
      std::lock_guard lock(present_mutex_);
      swapchain_->setVsyncEnabled(vsync_);
    }
#if defined(__APPLE__) && TARGET_OS_IPHONE
    // iOS stops an app that submits GPU work in the background: no frames until it is back, and
    // the GPU drained once (the app delegate's background callback waits for that, see Init).
    if (ios_background_.load(std::memory_order_acquire)) {
      if (!ios_drained_.load(std::memory_order_relaxed)) {
        RetireAll();
        ios_drained_.store(true, std::memory_order_release);
        REXLOG_INFO("[native] app in the background: rendering paused");
      }
      return false;
    }
#endif
    if (swapchain_->needsResize()) {
      RetireAll();  // also drains the submit thread
      if (!swapchain_->resize()) {
        framebuffers_.clear();
      }
      CreateFramebuffers();
      REXLOG_INFO("[native] swap chain {}x{}", swapchain_->getWidth(), swapchain_->getHeight());
    }
    return !swapchain_->isEmpty();  // minimized
  }

  // The frame into the window (bound: swap chain image `image`): MetalFX upscaling, the phone's
  // bars, then the frame counter and the menu over it. The game's frame and a generated one alike.
  void DrawWindow(plume::RenderCommandList* list, const plume::RenderFramebuffer* fb, plume::RenderTexture* front,
                  uint32_t front_descriptor, ImDrawData* menu_data, bool upscale = true, bool sdr = false) {
    // sdr: an 8-bit target of the swap chain's own format (the capture bundle), not the HDR swap chain.
    const plume::RenderFormat target_format = sdr ? kSwapchainFormat : swap_format_;
    uint32_t w = swapchain_->getWidth(), h = swapchain_->getHeight();
    list->setFramebuffer(fb);
    list->setViewports(plume::RenderViewport(0, 0, float(w), float(h)));
    list->setScissors(plume::RenderRect(0, 0, int32_t(w), int32_t(h)));
    if (front) {
      // Metal: MetalFX upscales the frame to the size it is shown at (up to 2x; the blit stretches
      // what is left), then that is presented in its place.
      uint32_t present_descriptor = front_descriptor;
      const int32_t upscaler = REXCVAR_GET(mgsv_native_metalfx) ? REXCVAR_GET(mgsv_native_upscaler) : 0;
      if (g_metal && backend_ok_ && upscaler == 1 && upscale) {
        float sw = float(w), sh = float(h);
        const float aspect = ShownAspect();  // the shape it is shown in
        if (sw > sh * aspect) sw = sh * aspect; else sh = sw / aspect;
        if (uint32_t d = backend_.MetalFxUpscale(list, front, uint32_t(sw), uint32_t(sh))) {
          present_descriptor = d;
          list->setFramebuffer(fb);
          list->setViewports(plume::RenderViewport(0, 0, float(w), float(h)));
          list->setScissors(plume::RenderRect(0, 0, int32_t(w), int32_t(h)));
        }
      }
      // Screens are not 16:9: keep the game's aspect ratio, with bars on the longer side
      // filled by a blurred copy of the frame (--mgsv_native_ambient_bars) or black.
      {
        // (Widescreen: the game's aspect ratio is the screen's, and the picture fills it.)
        float aspect = ShownAspect();
        // Widescreen: a 16:9-only full-screen layer (sniper scope, web page, save prompt) is shown
        // in the middle 16:9 of the picture with blurred bars beside it; the pause menu, drawn at
        // 16:9 over the whole frame (stretched by a wider screen), gets the frame shown at 16:9.
        // (Held: on after 2 frames in a row, off after 8 without, so no single frame flashes bars.)
        const bool paused = PauseMenuOpen();
        const bool seen169 = aspect > 16.0f / 9.0f + 0.01f &&
                             ((backend_ok_ && backend_.Overlay169ThisFrame()) || paused);
        overlay169_run_ = seen169 ? std::max(overlay169_run_, 0) + 1 : std::min(overlay169_run_, 0) - 1;
        const bool overlay169 = overlay169_shown_ ? overlay169_run_ > -8 : overlay169_run_ >= 2;
        if (overlay169 && paused) aspect = 16.0f / 9.0f;
        float fw = float(w), fh = float(h), vw = fw, vh = fh;
        if (fw > fh * aspect) vw = fh * aspect; else vh = fw / aspect;
        if (overlay169 != overlay169_shown_) {
          overlay169_shown_ = overlay169;
          REXLOG_INFO("[native] widescreen: 16:9 layer {} (side bars {})", overlay169 ? "on screen" : "gone",
                      overlay169 ? "on" : "off");
        }
        const bool bars = vw < fw - 1.0f || vh < fh - 1.0f;
        // (The 16:9 layer's bars are blurred as well, like the logos' and loading screens'.)
        const uint32_t ambient = (bars || overlay169) && backend_ok_ && REXCVAR_GET(mgsv_native_ambient_bars)
                                     ? backend_.AmbientShrink(list, present_descriptor)
                                     : 0;
        if (ambient) {
          list->setFramebuffer(fb);
          list->setViewports(plume::RenderViewport(0, 0, fw, fh));
          list->setScissors(plume::RenderRect(0, 0, int32_t(w), int32_t(h)));
          backend_.AmbientFill(list, ambient, w, h, float(REXCVAR_GET(mgsv_native_ambient_brightness)) / 100.0f,
                               target_format);
        } else {
          list->clearColor(0, plume::RenderColor(0.0f, 0.0f, 0.0f, 1.0f));
        }
        list->setViewports(plume::RenderViewport((fw - vw) * 0.5f, (fh - vh) * 0.5f, vw, vh));
        if (overlay169 && aspect > 16.0f / 9.0f + 0.01f) {
          const float cw = vw * (16.0f / 9.0f) / aspect;
          list->setScissors(plume::RenderRect(int32_t(std::lround((fw - cw) * 0.5f)), int32_t((fh - vh) * 0.5f),
                                              int32_t(std::lround((fw + cw) * 0.5f)), int32_t((fh + vh) * 0.5f)));
        }
      }
      uint32_t mode = sdr ? PresentMode() & ~Backend::kPresentHdr : PresentMode();
      // (GSR 1: the frame as the game made it, upscaled in the blit itself)
      if (upscaler == 2 && upscale && present_descriptor == front_descriptor) mode |= Backend::kPresentGsr;
      backend_.Blit(list, present_descriptor, target_format, mode, PresentPeak(), hdr_ && !sdr);
      list->setViewports(plume::RenderViewport(0, 0, float(w), float(h)));
      list->setScissors(plume::RenderRect(0, 0, int32_t(w), int32_t(h)));
    } else {
      list->clearColor(0, plume::RenderColor(0.12f, 0.0f, 0.12f, 1.0f));
    }
    if (backend_ok_ && REXCVAR_GET(mgsv_native_fps) && !hud::Mode())  // (the HUD shows the fps)
      backend_.DrawCounter(list, fps_value_, 8, 8, std::max(1u, h / 720), target_format);
    if (menu_data) backend_.DrawMenu(list, menu_data, target_format);
  }

  // MetalFX frame generation (--mgsv_native_metalfx_framegen): before the game's frame, the frame
  // between it and the previous one goes to the window, in a command list and present of its own.
  void PresentGenerated(uint32_t slot, plume::RenderTexture* front, ImDrawData* menu_data) {
    auto now = std::chrono::steady_clock::now();
    float dt = framegen_last_.time_since_epoch().count()
                   ? float(std::chrono::duration<double>(now - framegen_last_).count())
                   : 1.0f / 30.0f;
    framegen_last_ = now;
    dt = std::clamp(dt, 1.0f / 240.0f, 1.0f / 15.0f);
    plume::RenderCommandList* list = gen_lists_[slot][pair_[slot]].get();
    list->begin();
    plume::RenderTexture* generated = nullptr;
    const uint32_t descriptor = backend_.FrameGen(list, front, dt, &generated);
    generated_descriptor_ = descriptor;
    // Every 10 s: how many of the game's frames got a generated one before them, for the log.
    (descriptor ? framegen_made_ : framegen_skipped_)++;
    if (now - framegen_logged_ >= std::chrono::seconds(10)) {
      if (framegen_logged_.time_since_epoch().count())
        REXLOG_INFO("[native] frame generation: {} frames generated, {} without (no scene, a cut or a held frame), "
                    "game frame interval {:.1f} ms",
                    framegen_made_, framegen_skipped_, dt * 1000.0f);
      framegen_made_ = framegen_skipped_ = 0;
      framegen_logged_ = now;
    }
    uint32_t image = 0;
    bool acquired = false;
    if (descriptor) {
      std::lock_guard lock(present_mutex_);
      acquired = swapchain_->acquireTexture(gen_acquires_[slot].get(), &image);
    }
    if (!acquired) {
      list->end();
      submitter_.Push([this, list] {
        const plume::RenderCommandList* l = list;
        queue_cmd_->executeCommandLists(&l, 1, nullptr, 0, nullptr, 0, nullptr);
      });
      return;
    }
    plume::RenderTexture* target = swapchain_->getTexture(image);
    list->barriers(plume::RenderBarrierStage::GRAPHICS,
                   plume::RenderTextureBarrier(target, plume::RenderTextureLayout::COLOR_WRITE));
    DrawWindow(list, framebuffers_[image].get(), generated, descriptor, menu_data);
    list->barriers(plume::RenderBarrierStage::NONE,
                   plume::RenderTextureBarrier(target, plume::RenderTextureLayout::PRESENT));
    list->end();
    plume::RenderCommandSemaphore* wait = gen_acquires_[slot].get();
    plume::RenderCommandSemaphore* signal = release_[image].get();
    submitter_.Push([this, list, wait, signal, image] {
      plume::RenderCommandSemaphore* w = wait;
      plume::RenderCommandSemaphore* sg = signal;
      const plume::RenderCommandList* l = list;
      queue_cmd_->executeCommandLists(&l, 1, &w, 1, &sg, 1, nullptr);
      std::lock_guard lock(present_mutex_);
      Pace(true);
      swapchain_->present(image, &sg, 1);
    });
    fps_frames_++;
  }

  // The main display's refresh rate (Hz; 60 when unknown).
  static int32_t DisplayRefresh() {
#if defined(__APPLE__) && !TARGET_OS_IPHONE
    static int32_t hz = [] {
      CGDisplayModeRef mode = CGDisplayCopyDisplayMode(CGMainDisplayID());
      double r = mode ? CGDisplayModeGetRefreshRate(mode) : 0.0;
      if (mode) CGDisplayModeRelease(mode);
      return r >= 30.0 ? int32_t(std::lround(r)) : 60;
    }();
    return hz;
#else
    return 60;
#endif
  }

  // Frame pacing (--mgsv_native_metal_pacing): presents at least one frame interval apart (the
  // limit's, half of it with frame generation: 30 fps shown as 60). Under present_mutex_.
  void Pace(bool framegen) {
    if (!g_metal) return;
    const int32_t limit = REXCVAR_GET(mgsv_fps_limit);
    // Frame generation without a limit: the game at half the display's refresh rate, its frames and
    // the generated ones a refresh each (144 Hz: 72 + 72); a limit above that is held to it.
    const int32_t half_refresh = DisplayRefresh() / 2;
    const int32_t rate = framegen ? (limit > 0 ? std::min(limit, std::max(half_refresh, 30)) : std::max(half_refresh, 30))
                                  : (limit > 0 ? limit : 0);
    const double duration =
        rate > 0 && REXCVAR_GET(mgsv_native_metal_pacing) ? 1.0 / (rate * (framegen ? 2 : 1)) - 0.001 : 0.0;
    if (duration != present_minimum_) {
      present_minimum_ = duration;
      swapchain_->setPresentMinimumDuration(duration);
      swapchain_->setVsyncEnabled(duration > 0 || vsync_);  // the duration counts refreshes
    }
  }

  // Two frames in flight: frame N+1 is recorded while the GPU runs frame N, so a frame costs
  // max(record, GPU) instead of record + GPU. Shot and dump frames are waited for at once.
  void Present(FramePacket& frame) {
    const uint32_t slot = slot_;
    auto wait_start = std::chrono::steady_clock::now();
    Retire(slot);
    {
      // The pair this slot's previous frame used is idle now (its fence passed): reset it in the
      // background and record into the other pair.
      const int used = pair_[slot], next = used ^ 1;
      while (resetting_[slot][next].load(std::memory_order_acquire)) std::this_thread::yield();
      resetting_[slot][used].store(1, std::memory_order_relaxed);
      plume::RenderCommandList* a = lists_[slot][used].get();
      plume::RenderCommandList* b = present_lists_[slot][used].get();
      plume::RenderCommandList* g = gen_lists_[slot][used].get();
      std::vector<plume::RenderCommandList*> chunks;  // (record workers: the lists of the frame's other chunks)
      for (uint32_t i = 0; i < chunk_used_[slot][used]; i++) chunks.push_back(chunk_lists_[slot][used][i].get());
      chunk_used_[slot][used] = 0;
      std::atomic<int>* flag = &resetting_[slot][used];
      resetter_.Push([a, b, g, flag, chunks = std::move(chunks)] {
        a->resetAhead();
        b->resetAhead();
        g->resetAhead();
        for (plume::RenderCommandList* l : chunks) l->resetAhead();
        flag->store(0, std::memory_order_release);
      });
      pair_[slot] = next;
    }
    auto wait_end = std::chrono::steady_clock::now();
    // Until the slot is ready, the fence thread can still snapshot geometry if its wait expires.
    // MGSV: GPU execution order (the command processor's executed buffers); before the frame counts
    // as being recorded, which makes the command processor wait at fences for it.
    ApplyFenceCopies(frame);
    Validate(frame);
    list_ = lists_[slot][pair_[slot]].get();
    list_->begin();
    plume::g_exactBarrierStages = REXCVAR_GET(mgsv_native_exact_barriers);
    plume::g_clearLoadOps = REXCVAR_GET(mgsv_native_load_clears);
    gpu_timed_[slot] = bool(gpu_times_[slot]);
    if (gpu_timed_[slot]) {
      list_->resetQueryPool(gpu_times_[slot].get(), 0, 2);
      list_->writeTimestamp(gpu_times_[slot].get(), 0);
    }
    if (backend_ok_) backend_.BeginFrame(slot);
    // logs/dump_request (any content): same as F9, for scripted captures without keyboard focus.
    // The control files are polled on a background thread: a metadata lookup on the game's disk
    // (a USB hard disk busy streaming the world) blocked this thread for 100-450 ms every 64 frames.
    static std::atomic<bool> control_files_pending{false};
    static const bool control_poller = [] {
      std::thread([] {
        const std::filesystem::path paths[] = {LogPath("dump_request"), LogPath("menu_toggle"),
                                               LogPath("menu_set"), LogPath("diag_mode"),
                                               LogPath("capture_request")};
        for (;;) {
          std::error_code ec;
          for (const auto& p : paths)
            if (std::filesystem::exists(p, ec)) control_files_pending = true;
          std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
      }).detach();
      return true;
    }();
    (void)control_poller;
    if (frame.index % 64 == 0 && control_files_pending.exchange(false)) {
      std::error_code ec;
      auto request = std::filesystem::path(LogPath("dump_request"));
      if (std::filesystem::exists(request, ec)) {
        std::filesystem::remove(request, ec);
        key_dump_ = true;
      }
      // logs/capture_request (any content): a capture bundle (scripted tests).
      auto capture = std::filesystem::path(LogPath("capture_request"));
      if (std::filesystem::exists(capture, ec)) {
        std::filesystem::remove(capture, ec);
        key_capture_ = true;
      }
      // logs/menu_toggle (any content): same as Esc, for testing the menu without a keyboard.
      auto toggle = std::filesystem::path(LogPath("menu_toggle"));
      if (std::filesystem::exists(toggle, ec)) {
        std::filesystem::remove(toggle, ec);
        menu::OnEscape();
      }
      // logs/menu_set ("name=value"): sets a menu setting the way its control does.
      auto set = std::filesystem::path(LogPath("menu_set"));
      if (std::filesystem::exists(set, ec)) {
        std::ifstream in(set);
        std::string line;
        std::getline(in, line);
        in.close();
        std::filesystem::remove(set, ec);
        if (auto eq = line.find('='); eq != std::string::npos) menu::TestSet(line.substr(0, eq), line.substr(eq + 1));
      }
      // logs/diag_mode (a mode number): sets the F11 tree diagnostic, then is removed.
      auto diag = std::filesystem::path(LogPath("diag_mode"));
      if (std::filesystem::exists(diag, ec)) {
        std::ifstream in(diag);
        uint32_t mode = 0;
        in >> mode;
        in.close();
        std::filesystem::remove(diag, ec);
        SetDiagMode(mode);
      }
    }
    if (backend_ok_ && key_dump_.exchange(false)) {
      if (REXCVAR_GET(mgsv_native) == "shadow") {
        // The emulated renderer dumps a window of frames from now on (logs/emu_dump, SDK patch;
        // its resolves are only readable with readback on, switched on around the dump). The native
        // dump is taken a few frames later so that it falls inside that window: the tools then find
        // its twin by draw constants even while the camera moves.
        if (readback_restore_.empty()) readback_restore_ = rex::cvar::GetFlagByName("readback_resolve");
        rex::cvar::SetFlagByName("readback_resolve", "full");
        // 8 frames: twins have matched at window positions 0-3; every dumped frame is slow.
        rex::cvar::SetFlagByName("emu_draw_dump_window", "8");
        rex::cvar::SetFlagByName("emu_resolve_dump_frame", "-1");
        native_dump_at_ = frame.index + 6;
        readback_restore_at_ = frame.index + 16;  // the emulated frame count runs a few ahead
      } else {
        native_dump_at_ = frame.index;
      }
    }
    if (const uint64_t g = g_dump_from_guest.load(std::memory_order_relaxed); backend_ok_ && g && frame.index >= g) {
      g_dump_from_guest.store(0, std::memory_order_relaxed);
      native_dump_at_ = frame.index;
    }
    if (backend_ok_ && native_dump_at_ && frame.index >= native_dump_at_) {
      native_dump_at_ = 0;
      REXLOG_INFO("[native] F9: dumping guest frame {}", frame.index);
      backend_.RequestDump();
    }
    if (!readback_restore_.empty() && frame.index >= readback_restore_at_) {
      rex::cvar::SetFlagByName("readback_resolve", readback_restore_);
      readback_restore_.clear();
    }
    uint32_t front_descriptor = 0;
    auto record_start = std::chrono::steady_clock::now();
    const double record_cpu_start = ThreadCpuMs();
    // MGSV_NATIVE_NO_BACKEND=1: present only a clear (bisects GPU hangs between the game's frame
    // and the swap chain path).
    static const bool no_backend = std::getenv("MGSV_NATIVE_NO_BACKEND") != nullptr;
    plume::RenderCommandList* record_list = list_;
    // --mgsv_native_record_thread: a second thread only makes the Vulkan calls;
    // --mgsv_native_record_workers: that many threads also finish the draws (Backend::Execute's
    // `stream`), each chunk of the frame into a command list of its own.
    const int32_t worker_count = REXCVAR_GET(mgsv_native_record_workers);
    const bool workers = worker_count > 0;
    const bool deferred = workers || REXCVAR_GET(mgsv_native_record_thread);
    if (deferred) {
      if (!deferred_)
        deferred_ = std::make_unique<DeferredCommandList>([] {
          PinToCores(REXCVAR_GET(mgsv_native_record_worker_cores));
          // No QoS class on purpose: on the iPhone the worker then runs on the efficiency cores. Its
          // draws take 1.3-1.9x longer there and the render thread waits for them, but 30 fps held
          // and the whole process used less CPU (iPhone 17, 12-06): the cooler choice.
        });
      if (const int32_t cores = REXCVAR_GET(mgsv_native_record_worker_cores); cores != worker_cores_) {
        worker_cores_ = cores;
        deferred_->Reconfigure();
      }
      deferred_->Begin(list_, uint32_t(std::max(worker_count, 1)), [this, slot]() -> plume::RenderCommandList* {
        auto& lists = chunk_lists_[slot][pair_[slot]];
        uint32_t& used = chunk_used_[slot][pair_[slot]];
        if (used == lists.size()) lists.push_back(queue_cmd_->createCommandList());
        plume::RenderCommandList* l = lists[used++].get();
        l->begin();
        return l;
      });
      record_list = deferred_.get();
    }
    plume::RenderTexture* front = backend_ok_ && !no_backend
                                      ? backend_.Execute(frame, record_list, &front_descriptor,
                                                         workers ? deferred_.get() : nullptr)
                                      : nullptr;
    if (deferred) timing_.replay_wait_sum += deferred_->Finish();
    if (const int32_t pad = REXCVAR_GET(mgsv_native_record_pad_ms); pad > 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(pad));
    // --mgsv_native_early_fence: nothing below reads the frame's guest memory, except a dump
    // (WriteDump decodes guest textures), the flicker inspector and a replay capture.
    if (REXCVAR_GET(mgsv_native_early_fence) && !(backend_ok_ && backend_.Dumping()) &&
        !REXCVAR_GET(mgsv_native_flicker_catch) && !REXCVAR_GET(mgsv_native_replay) && !key_replay_.load()) {
      FenceCopiesRecorded(frame.index);
      fence_released_ = frame.index + 1;
    }
    // The frame's rendering goes to the GPU now, in a command buffer of its own; only the copy
    // into the window waits for a drawable. As one submission, the whole frame waited for the
    // swap chain image (MoltenVK: ~4 ms of GPU idle per frame on the M1).
    auto record_end = std::chrono::steady_clock::now();
    const double record_cpu_end = ThreadCpuMs();
    {
      // The frame's lists in order: the main one, then (record workers) one per later chunk.
      std::vector<plume::RenderCommandList*> lists;
      if (deferred) lists = deferred_->Lists();
      else lists.push_back(list_);
      if (gpu_timed_[slot]) lists.back()->writeTimestamp(gpu_times_[slot].get(), 1);
      // Ended on the submit thread: vkEndCommandBuffer finalizes the whole frame's commands (~5%
      // of the render thread on the S23 FE's Adreno driver), and nothing records into these lists
      // again before their fence (the present list goes after them on the same thread).
      submitter_.Push([this, lists = std::move(lists)] {
        std::vector<const plume::RenderCommandList*> submit;
        for (plume::RenderCommandList* l : lists) {
          l->end();
          submit.push_back(l);
        }
        queue_cmd_->executeCommandLists(submit.data(), uint32_t(submit.size()), nullptr, 0, nullptr, 0, nullptr);
      });
    }
    auto main_submit_end = std::chrono::steady_clock::now();
    // Frames presented over the last second, drawn in the top-left corner (--mgsv_native_fps), and
    // the menu: built once, drawn over the generated frame and the game's alike.
    auto now = std::chrono::steady_clock::now();
    fps_frames_++;
    double fps_elapsed = std::chrono::duration<double>(now - fps_since_).count();
    if (fps_elapsed >= 1.0) {
      fps_value_ = uint32_t(fps_frames_ / fps_elapsed + 0.5);
      fps_frames_ = 0;
      fps_since_ = now;
    }
    ImDrawData* menu_data = nullptr;
    if (backend_ok_) {
      const uint32_t mw = swapchain_->getWidth(), mh = swapchain_->getHeight();
      double frame_ms = fps_value_ ? 1000.0 / fps_value_ : 0.0;
      menu_data = menu::Frame(mw, mh, fps_value_, frame_ms, PendingShaders() + backend_.Preparing());
    }
    const bool framegen = front && g_metal && backend_ok_ && REXCVAR_GET(mgsv_native_metalfx_framegen);
    generated_descriptor_ = 0;
    if (framegen) PresentGenerated(slot, front, menu_data);
    uint32_t image = 0;
    list_ = present_lists_[slot][pair_[slot]].get();
    list_->begin();
    bool acquired;
    {
      std::lock_guard lock(present_mutex_);
      acquired = swapchain_->acquireTexture(acquires_[slot].get(), &image);
    }
    if (!acquired) {
      list_->end();
      if (backend_ok_) backend_.EndFrame(slot);
      const plume::RenderCommandList* lists = list_;
      plume::RenderCommandFence* fence = fences_[slot].get();
      submitter_.Push([this, lists, fence] {
        const plume::RenderCommandList* l = lists;
        queue_cmd_->executeCommandLists(&l, 1, nullptr, 0, nullptr, 0, fence);
      });
      in_flight_[slot] = true;
      slot_ = (slot + 1) % Backend::kFramesInFlight;
      return;
    }
    auto acquire_end = std::chrono::steady_clock::now();
    plume::RenderTexture* target = swapchain_->getTexture(image);
    swap_target_ = target;
    swap_image_ = image;
    list_->barriers(plume::RenderBarrierStage::GRAPHICS,
                    plume::RenderTextureBarrier(target, plume::RenderTextureLayout::COLOR_WRITE));
    list_->setFramebuffer(framebuffers_[image].get());
    uint32_t w = swapchain_->getWidth(), h = swapchain_->getHeight();
    list_->setViewports(plume::RenderViewport(0, 0, float(w), float(h)));
    list_->setScissors(plume::RenderRect(0, 0, int32_t(w), int32_t(h)));
    const bool capture = front && backend_ok_ && key_capture_.exchange(false);
    if (capture) {
      capture_dir_ = fmt::format("{}/{:06}", LogPath("capture"), frame.index);
      std::error_code ec;
      std::filesystem::create_directories(capture_dir_, ec);
      REXLOG_INFO("[native] capture: guest frame {} to {}", frame.index, capture_dir_);
    }
    bool shot = front && (capture || WantShot(frame.index));
    if (shot) {
      // Blit the front buffer (whatever its format) into an RGBA8 capture target, read it back
      // and write it as PPM once the fence passed.
      if (!shot_tex_) {
        shot_tex_ = device_->createTexture(
            plume::RenderTextureDesc::ColorTarget(kShotW, kShotH, plume::RenderFormat::R8G8B8A8_UNORM));
        const plume::RenderTexture* color = shot_tex_.get();
        plume::RenderFramebufferDesc fb;
        fb.colorAttachments = &color;
        fb.colorAttachmentsCount = 1;
        shot_fb_ = device_->createFramebuffer(fb);
        readback_ = device_->createBuffer(plume::RenderBufferDesc::ReadbackBuffer(uint64_t(kShotW) * kShotH * 4));
        for (auto& rb : shot_readbacks_)
          rb = device_->createBuffer(plume::RenderBufferDesc::ReadbackBuffer(uint64_t(kShotW) * kShotH * 4));
      }
      // Recordings take a shot every 2nd frame: those are written when their slot retires (the
      // render thread waiting for the GPU on every shot froze the game for 15-60 s in loads).
      const bool async_shot = !capture && !(backend_ok_ && backend_.Dumping());
      plume::RenderBuffer* shot_buffer = async_shot ? shot_readbacks_[slot].get() : readback_.get();
      if (async_shot) shot_pending_[slot] = {int64_t(frame.index), ab_phase_};
      list_->barriers(plume::RenderBarrierStage::GRAPHICS,
                      plume::RenderTextureBarrier(shot_tex_.get(), plume::RenderTextureLayout::COLOR_WRITE));
      list_->setFramebuffer(shot_fb_.get());
      list_->setViewports(plume::RenderViewport(0, 0, float(kShotW), float(kShotH)));
      list_->setScissors(plume::RenderRect(0, 0, int32_t(kShotW), int32_t(kShotH)));
      // MGSV_FRAMEGEN_SHOT=1 (testing): shots of the generated frame instead of the game's.
      static const bool framegen_shot = std::getenv("MGSV_FRAMEGEN_SHOT") != nullptr;
      backend_.Blit(list_, framegen_shot && generated_descriptor_ ? generated_descriptor_ : front_descriptor,
                    plume::RenderFormat::R8G8B8A8_UNORM, REXCVAR_GET(mgsv_native_tv_look) ? Backend::kPresentTvLook : 0);
      list_->barriers(plume::RenderBarrierStage::COPY,
                      plume::RenderTextureBarrier(shot_tex_.get(), plume::RenderTextureLayout::COPY_SOURCE));
      list_->copyTextureRegion(plume::RenderTextureCopyLocation::PlacedFootprint(
                                   shot_buffer, plume::RenderFormat::R8G8B8A8_UNORM, kShotW, kShotH, 1, kShotW),
                               plume::RenderTextureCopyLocation::Subresource(shot_tex_.get()));
      list_->barriers(plume::RenderBarrierStage::GRAPHICS,
                      plume::RenderTextureBarrier(target, plume::RenderTextureLayout::COLOR_WRITE));
      list_->setFramebuffer(framebuffers_[image].get());
      list_->setViewports(plume::RenderViewport(0, 0, float(w), float(h)));
      list_->setScissors(plume::RenderRect(0, 0, int32_t(w), int32_t(h)));
    }
    // logs/record_request (its content: a frame count, default 240): every presented frame from now
    // into logs/record/ as 1280x720 PPM (scripted glitch hunts).
    if (record_left_ == 0) {
      auto req = std::filesystem::path(LogPath("record_request"));
      std::error_code ec;
      if (std::filesystem::exists(req, ec)) {
        std::ifstream in(req);
        int n = 240;
        in >> n;
        std::filesystem::remove(req, ec);
        record_left_ = uint32_t(std::clamp(n, 1, 2000));
        std::filesystem::create_directories(LogPath("record"), ec);
        REXLOG_INFO("[native] recording {} frames to logs/record", record_left_);
      }
    }
    if (front && (REXCVAR_GET(mgsv_native_flicker_catch) || REXCVAR_GET(mgsv_native_replay) || record_left_)) {
      if (backend_ok_) {
        auto st = backend_.LastStats();
        flick_stats_[slot] = fmt::format("{} draws, {} skipped, {} read after a rewrite, {} new pipelines, "
                                         "{} texture uploads{}{}",
                                         st.draws, st.skipped, st.rewritten, st.pipelines_created, st.textures,
                                         backend_.SlowReport().empty() ? "" : "; slow: ", backend_.SlowReport());
      }
      if (backend_ok_ && REXCVAR_GET(mgsv_native_flicker_catch)) flick_notes_[slot] = backend_.LastNotes();
      FlickerCapture(slot, frame.index, front_descriptor, w, h);
    }
    if (key_replay_.exchange(false)) WriteReplay(frame.index);
    DrawWindow(list_, framebuffers_[image].get(), front, front_descriptor, menu_data);
    if (capture) RecordCapture(front, front_descriptor, menu_data, w, h);
    list_->barriers(plume::RenderBarrierStage::NONE,
                    plume::RenderTextureBarrier(target, plume::RenderTextureLayout::PRESENT));
    list_->end();
    if (backend_ok_) backend_.EndFrame(slot);
    const plume::RenderCommandList* lists = list_;
    plume::RenderCommandSemaphore* wait = acquires_[slot].get();
    plume::RenderCommandSemaphore* signal = release_[image].get();
    plume::RenderCommandFence* fence = fences_[slot].get();
    submitter_.Push([this, lists, wait, signal, fence, image, framegen] {
      plume::RenderCommandSemaphore* w = wait;
      plume::RenderCommandSemaphore* sg = signal;
      const plume::RenderCommandList* l = lists;
      queue_cmd_->executeCommandLists(&l, 1, &w, 1, &sg, 1, fence);
      std::lock_guard lock(present_mutex_);
      Pace(framegen);
      swapchain_->present(image, &sg, 1);
    });
    auto submit_end = std::chrono::steady_clock::now();
    auto present_end = submit_end;
    in_flight_[slot] = true;
    slot_ = (slot + 1) % Backend::kFramesInFlight;
    auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
    timing_.Add(ms(record_end - record_start), ms(wait_end - wait_start));
    last_record_ms_ = ms(record_end - record_start);
    last_record_cpu_ms_ = record_cpu_end - record_cpu_start;
    ab_slot_phase_[slot] = ab_phase_;
    // Hitch log: a present more than 25 ms after the previous one (50 ms on phones, where 30 fps
    // frames are 33 ms: every frame was a "hitch" and the log grew by megabytes a minute), with what
    // this frame cost.
#if (defined(__APPLE__) && TARGET_OS_IPHONE)
    constexpr double kHitchBaseMs = 50.0;
#else
    constexpr double kHitchBaseMs = 25.0;
#endif
    // (and at least 1.5 frames of the frame-rate lock: a Mac locked to 30 fps logged every frame)
    const int32_t hitch_lock = REXCVAR_GET(mgsv_fps_limit);
    const double kHitchMs = hitch_lock > 0 ? std::max(kHitchBaseMs, 1500.0 / hitch_lock) : kHitchBaseMs;
    double interval = last_present_.time_since_epoch().count() ? ms(present_end - last_present_) : 0;
    last_present_ = present_end;
    if (hud::Mode() && backend_ok_) {
      const auto st = backend_.LastStats();
      hud::OnFrame(interval, ms(record_end - record_start), st.textures, st.pipelines_created, st.draws);
    }
    if (REXCVAR_GET(mgsv_native_frame_log) && backend_ok_) {
      static FILE* frame_log = [] {
        std::error_code ec;
        std::filesystem::create_directories(LogPath(""), ec);
        FILE* f = std::fopen(LogPath("frames.csv").c_str(), "w");
        if (f) std::fprintf(f, "frame,interval_ms,wait_ms,record_ms,acquire_ms,submit_ms,new_pipelines,textures,draws,skipped,generated\n");
        return f;
      }();
      if (frame_log) {
        auto st = backend_.LastStats();
        std::fprintf(frame_log, "%llu,%.2f,%.2f,%.2f,%.2f,%.2f,%u,%u,%u,%u,%d\n", (unsigned long long)frame.index, interval,
                     ms(wait_end - wait_start), ms(record_end - record_start), ms(acquire_end - record_end),
                     ms(submit_end - acquire_end), st.pipelines_created, st.textures, st.draws, st.skipped,
                     generated_descriptor_ ? 1 : 0);
        if (frame.index % 30 == 0) std::fflush(frame_log);
      }
      // (when each frame actually reached the screen: logs/presented.csv, one time a line)
      plume::g_presentedLog.store(true, std::memory_order_relaxed);
      static FILE* presented_log = [] { return std::fopen(LogPath("presented.csv").c_str(), "w"); }();
      if (presented_log) {
        std::vector<double> times, ready;
        {
          std::lock_guard lock(plume::g_presentedMutex);
          times.swap(plume::g_presentedTimes);
          ready.swap(plume::g_readyTimes);
        }
        for (double t : times) std::fprintf(presented_log, "%.6f\n", t);
        static FILE* ready_log = [] { return std::fopen(LogPath("ready.csv").c_str(), "w"); }();
        if (ready_log) {
          for (double t : ready) std::fprintf(ready_log, "%.6f\n", t);
          if (frame.index % 30 == 0) std::fflush(ready_log);
        }
        if (frame.index % 30 == 0) std::fflush(presented_log);
      }
    }
    // (the warm-up's compiles count too: after an install the cache was otherwise saved only once
    // the frame itself had compiled something)
    if (backend_ok_) MaybeSavePipelineCache(backend_.LastStats().pipelines_created + backend_.TakeWarmCompiled());
    if (backend_ok_ && !backend_.SlowReport().empty())
      REXLOG_INFO("[native] slow record at guest frame {}: {}", frame.index, backend_.SlowReport());
    if (interval > kHitchMs && backend_ok_) {
      auto st = backend_.LastStats();
      REXLOG_INFO("[native] hitch {:.1f} ms at guest frame {}: record {:.1f} ms, wait {:.1f} ms, {} new pipelines, "
                  "{} textures, {} draws (misses: shaders {:.1f} pipelines {:.1f} textures {:.1f} ms; resolves {:.1f} ms)",
                  interval, frame.index, ms(record_end - record_start), ms(wait_end - wait_start),
                  st.pipelines_created, st.textures, st.draws, st.shader_ms, st.pipeline_ms, st.texture_ms,
                  st.resolve_ms);
    }
    timing_.acquire_sum += ms(acquire_end - main_submit_end);
    timing_.submit_sum += ms(submit_end - record_end);
    timing_.present_sum += ms(present_end - submit_end);
    if ((shot && shot_pending_[slot].first < 0) || (backend_ok_ && backend_.Dumping())) {
      // Plume's waitForCommandFence also resets the fence: wait exactly once per submit.
      queue_cmd_->waitForCommandFence(fences_[slot].get());
      in_flight_[slot] = false;
      if (backend_ok_) {
        backend_.WriteDump();
        backend_.FrameComplete(slot);
      }
      if (shot && shot_pending_[slot].first < 0) WriteShot(frame.index, ab_slot_phase_[slot]);
      if (capture) WriteCapture(frame.index);
    }
    TrackLog(frame.index, interval);
  }

  // Capture bundle (RequestCapture): the window's picture drawn again into a texture of the swap
  // chain's size and format, read back after the fence. The texture and its readback are freed
  // once written (~25 MB at phone resolution; a capture with the replay and dump ran out of memory).
  void RecordCapture(plume::RenderTexture* front, uint32_t front_descriptor, ImDrawData* menu_data, uint32_t w,
                     uint32_t h) {
    if (!capture_tex_[0] || capture_w_ != w || capture_h_ != h) {
      for (int i = 0; i < 1; i++) {
        capture_tex_[i] = device_->createTexture(plume::RenderTextureDesc::ColorTarget(w, h, kSwapchainFormat));
        const plume::RenderTexture* color = capture_tex_[i].get();
        plume::RenderFramebufferDesc fb;
        fb.colorAttachments = &color;
        fb.colorAttachmentsCount = 1;
        capture_fb_[i] = device_->createFramebuffer(fb);
        capture_rb_[i] = device_->createBuffer(plume::RenderBufferDesc::ReadbackBuffer(uint64_t(w) * h * 4));
      }
      capture_w_ = w, capture_h_ = h;
    }
    for (int i = 0; i < 1; i++) {
      list_->barriers(plume::RenderBarrierStage::GRAPHICS,
                      plume::RenderTextureBarrier(capture_tex_[i].get(), plume::RenderTextureLayout::COLOR_WRITE));
      DrawWindow(list_, capture_fb_[i].get(), front, front_descriptor, menu_data, true, true);
      list_->barriers(plume::RenderBarrierStage::COPY,
                      plume::RenderTextureBarrier(capture_tex_[i].get(), plume::RenderTextureLayout::COPY_SOURCE));
      list_->copyTextureRegion(plume::RenderTextureCopyLocation::PlacedFootprint(capture_rb_[i].get(), kSwapchainFormat,
                                                                                 w, h, 1, w),
                               plume::RenderTextureCopyLocation::Subresource(capture_tex_[i].get()));
    }
    // The swap chain image again (the menu and counter draws above changed the bound framebuffer).
    list_->setFramebuffer(framebuffers_[swap_image_].get());
    capture_report_ = backend_.CaptureReport();
  }

  void WriteCapture(uint64_t index) {
    const bool bgra = kSwapchainFormat == plume::RenderFormat::B8G8R8A8_UNORM;
    static const char* kNames[1] = {"window"};
    for (int i = 0; i < 1; i++) {
      const uint8_t* px = static_cast<const uint8_t*>(capture_rb_[i]->map());
      if (FILE* f = std::fopen(fmt::format("{}/{}_{}x{}.ppm", capture_dir_, kNames[i], capture_w_, capture_h_).c_str(), "wb")) {
        std::fprintf(f, "P6\n%u %u\n255\n", capture_w_, capture_h_);
        std::vector<uint8_t> rgb(size_t(capture_w_) * 3);
        for (uint32_t y = 0; y < capture_h_; y++) {
          const uint8_t* p = px + size_t(y) * capture_w_ * 4;
          for (uint32_t x = 0; x < capture_w_; x++) {
            rgb[3 * x] = p[4 * x + (bgra ? 2 : 0)];
            rgb[3 * x + 1] = p[4 * x + 1];
            rgb[3 * x + 2] = p[4 * x + (bgra ? 0 : 2)];
          }
          std::fwrite(rgb.data(), 1, rgb.size(), f);
        }
        std::fclose(f);
      }
      capture_rb_[i]->unmap();
    }
    PlayerPose pose = player_pose_.load();
    static const char* kContexts[] = {"on foot", "car", "motorbike", "bicycle", "aircraft", "boat", "submarine",
                                      "parachute", "pause menu"};
    std::string info = fmt::format("guest frame {}\nwindow {}x{} (swap chain), {} fps shown\n", index, capture_w_,
                                   capture_h_, fps_value_);
    if (pose.valid)
      info += fmt::format("player position: {:.3f} {:.3f} {:.3f}, heading {:.1f}, {}\n", pose.x, pose.y, pose.z,
                          pose.heading, kContexts[std::clamp(pose.context, 0, 8)]);
    info += capture_report_;
    info += "settings:";
    for (const char* name : {"mgsv_native_api", "mgsv_native_render_scale", "mgsv_native_metalfx", "mgsv_native_metalfx_aa",
                             "mgsv_native_metalfx_framegen", "mgsv_fps_limit", "mgsv_native_metal_pacing",
                             "mgsv_native_ambient_bars", "mgsv_native_texture_budget_mb", "mgsv_native_fence_copy_budget_mb",
                             "mgsv_native_vsync"})
      info += fmt::format(" {}={}", name, rex::cvar::GetFlagByName(name));
    info += fmt::format("\nfiles: game_1280x720.ppm (the game's frame), {0}_{1}x{2}.ppm (as shown); the frames "
                        "before: logs/replay/{3:06}; the next frame's targets: logs/native_dump\n",
                        kNames[0], capture_w_, capture_h_, index);
    std::ofstream(capture_dir_ + "/info.txt") << info;
    REXLOG_INFO("[native] capture written: {}\n{}", capture_dir_, info);
    menu::SetNotice("Capture saved", 3.0);
    if (REXCVAR_GET(mgsv_native_replay)) WriteReplay(index);
    key_dump_ = true;  // the next frame's render targets (logs/native_dump)
    capture_dir_.clear();
    for (auto& t : capture_tex_) t.reset();
    for (auto& f : capture_fb_) f.reset();
    for (auto& b : capture_rb_) b.reset();
  }

  // logs/track.csv (--mgsv_native_frame_log): once a second the player's position, the camera and
  // the frame interval, to find where and when something was seen.
  void TrackLog(uint64_t index, double interval) {
    if (!REXCVAR_GET(mgsv_native_frame_log) || !backend_ok_ || index % 30) return;
    static FILE* track = [] {
      FILE* f = std::fopen(LogPath("track.csv").c_str(), "w");
      if (f) std::fprintf(f, "time_s,frame,x,y,z,heading,context,cam_x,cam_y,cam_z,fwd_x,fwd_y,fwd_z,interval_ms,fps\n");
      return f;
    }();
    if (!track) return;
    static const auto start = std::chrono::steady_clock::now();
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    PlayerPose p = player_pose_.load();
    float cam[3] = {}, fwd[3] = {};
    backend_.CameraPose(cam, fwd);
    std::fprintf(track, "%.1f,%llu,%.2f,%.2f,%.2f,%.1f,%d,%.2f,%.2f,%.2f,%.3f,%.3f,%.3f,%.1f,%u\n", t,
                 (unsigned long long)index, p.x, p.y, p.z, p.heading, p.context, cam[0], cam[1], cam[2], fwd[0], fwd[1],
                 fwd[2], interval, fps_value_);
    std::fflush(track);
  }

  // MGSV_NATIVE_SHOT_DIR (+ MGSV_SHOT_SECS, default 10, or MGSV_SHOT_FRAMES): periodic PPM captures of the native
  // front buffer, comparable with the emulated renderer's MGSV_SHOT_DIR captures.
  // A relative MGSV_NATIVE_SHOT_DIR is under logs/ (on a phone the app's folder is unknown to the
  // launch command: devicectl -e '{"MGSV_NATIVE_SHOT_DIR":"shots"}').
  std::string ShotDir() {
    const char* dir = std::getenv("MGSV_NATIVE_SHOT_DIR");
    if (!dir || !*dir) return LogPath("shots");
    if (std::filesystem::path(dir).is_absolute()) return dir;
    static const std::string under_logs = [&] {
      std::string p = LogPath(dir);
      std::error_code ec;
      std::filesystem::create_directories(p, ec);
      return p;
    }();
    return under_logs;
  }

  bool WantShot(uint64_t index) {
    if (key_shot_.exchange(false)) {
      std::error_code ec;
      std::filesystem::create_directories(ShotDir(), ec);
      REXLOG_INFO("[native] F10: screenshot of guest frame {} to {}", index, ShotDir());
      return true;
    }
    const char* dir = std::getenv("MGSV_NATIVE_SHOT_DIR");
    if (!dir || !*dir) return false;
    const char* secs = std::getenv("MGSV_SHOT_SECS");
    uint64_t every = uint64_t(std::max(1, secs ? std::atoi(secs) : 10)) * 30;
    // MGSV_SHOT_FRAMES: a cadence in frames (tools/native/ab_shots_diff.py wants 15).
    if (const char* frames = std::getenv("MGSV_SHOT_FRAMES"); frames && std::atoi(frames) > 0)
      every = uint64_t(std::atoi(frames));
    if (index % every != 0) return false;
    // MGSV_SHOT_STOP_FILE: once that file exists, no more shots (benchmarks: shots only to get
    // through the menus).
    static const char* stop = std::getenv("MGSV_SHOT_STOP_FILE");
    static bool stopped = false;
    if (stop && !stopped && std::filesystem::exists(stop)) stopped = true;
    return !stopped;
  }

  // ab_phase: the --mgsv_native_ab side this frame was drawn with (-1: none), kept in the name so
  // captures can be compared per side (tools/android/walk_squares.sh).
  void WriteShot(uint64_t index, int ab_phase = -1, plume::RenderBuffer* buffer = nullptr) {
    if (!buffer) buffer = readback_.get();
    std::string path = !capture_dir_.empty() ? capture_dir_ + "/game_1280x720.ppm"
                       : ab_phase >= 0   ? fmt::format("{}/native_{:06}_ab{}.ppm", ShotDir(), index, ab_phase)
                                         : fmt::format("{}/native_{:06}.ppm", ShotDir(), index);
    // Packed to RGB here, written on a writer thread: 921,600 3-byte fwrites per shot on the render
    // thread (every 2nd frame for intro recordings) slowed it enough to stall the game and its audio.
    std::vector<uint8_t> rgb;
    {
      const char* header = "P6\n";
      const std::string head = fmt::format("{}{} {}\n255\n", header, kShotW, kShotH);
      rgb.resize(head.size() + size_t(kShotW) * kShotH * 3);
      std::memcpy(rgb.data(), head.data(), head.size());
      const uint8_t* px = static_cast<const uint8_t*>(buffer->map());
      uint8_t* o = rgb.data() + head.size();
      for (uint32_t i = 0; i < kShotW * kShotH; i++, o += 3) o[0] = px[4 * i], o[1] = px[4 * i + 1], o[2] = px[4 * i + 2];
      buffer->unmap();
    }
    ShotWriter().Push(std::move(path), std::move(rgb), index);
  }
  struct ShotWriterQueue {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::pair<std::string, std::vector<uint8_t>>> q;
    // MGSV_SHOT_PIPE=FILE.mp4 (intro recordings): every shot goes, headerless, into one hardware
    // H.264 encode stamped with wall-clock time, instead of image files converted one process each
    // (~15 conversions a second starved the game's loading threads: 10-26 s holds in recordings).
    FILE* pipe = nullptr;
    FILE* times = nullptr;
    size_t header = 0;
    std::mutex pipe_mutex;
    void Close() {  // at exit: the encoder finishes the file
      std::lock_guard plock(pipe_mutex);
      if (pipe) pclose(pipe), pipe = nullptr;
      if (times) std::fclose(times), times = nullptr;
    }
    void Push(std::string path, std::vector<uint8_t> data, uint64_t index) {
      {
        std::lock_guard lock(m);
        if (q.size() >= 8) return;  // the disk is behind: drop this shot rather than stall the renderer
        if (times) {
          const double now = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
          std::fprintf(times, "native_%06llu %.6f\n", (unsigned long long)index, now);
          std::fflush(times);
        }
        q.emplace_back(std::move(path), std::move(data));
      }
      cv.notify_one();
    }
    ShotWriterQueue() {
      if (const char* out = std::getenv("MGSV_SHOT_PIPE"); out && *out) {
        // (MGSV_SHOT_ENC: the encoder arguments, e.g. "-f null" to time capture without encoding)
        const char* enc = std::getenv("MGSV_SHOT_ENC");
        const std::string cmd = fmt::format(
            "ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s {}x{} -use_wallclock_as_timestamps 1 -i - "
            "{} -fps_mode passthrough '{}'",
            kShotW, kShotH, enc && *enc ? enc : "-c:v h264_videotoolbox -b:v 10M", out);
        pipe = popen(cmd.c_str(), "w");
        times = std::fopen((std::string(out) + ".times").c_str(), "w");
        header = fmt::format("P6\n{} {}\n255\n", kShotW, kShotH).size();
        std::atexit([] { ShotWriter().Close(); });
      }
      std::thread([this] {
        for (;;) {
          std::pair<std::string, std::vector<uint8_t>> item;
          {
            std::unique_lock lock(m);
            cv.wait(lock, [&] { return !q.empty(); });
            item = std::move(q.front());
            q.pop_front();
          }
          if (pipe) {
            {
              std::lock_guard plock(pipe_mutex);
              if (pipe) std::fwrite(item.second.data() + header, 1, item.second.size() - header, pipe);
            }
            // (every 16th shot also as a file: tools/auto_start.py reads the menus from them)
            if (item.first.find("native_") == std::string::npos ||
                std::atoi(item.first.c_str() + item.first.rfind("native_") + 7) % 16 != 0)
              continue;
          }
          // Written under a temporary name: watchers never see a half-written file.
          const std::string tmp = item.first + ".part";
          if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
            std::fwrite(item.second.data(), 1, item.second.size(), f);
            std::fclose(f);
            std::rename(tmp.c_str(), item.first.c_str());
          }
        }
      }).detach();
    }
  };
  static ShotWriterQueue& ShotWriter() { static ShotWriterQueue w; return w; }

  std::string SpirvDir() {
    std::string dir = REXCVAR_GET(mgsv_native_spirv_dir);
    if (dir.empty()) dir = DefaultSpirvDir();
    return dir;
  }

  bool HaveShader(bool pixel, uint64_t hash) {
    auto key = hash ^ (pixel ? 1ull << 63 : 0);
    if (have_shader_generation_ != CompileGeneration()) {
      have_shader_generation_ = CompileGeneration();
      std::erase_if(have_shader_, [](const auto& kv) { return !kv.second; });
    }
    auto it = have_shader_.find(key);
    if (it != have_shader_.end()) return it->second;
    // Diagnostic only: answered from memory (a lookup on the busy game disk stalled this thread).
    std::string name = fmt::format("{}_{:016X}", pixel ? "ps" : "vs", hash);
    bool ok = hash && (Backend::SpirvListed(name + ".spv") || ShaderOnDisk(name));
    have_shader_[key] = ok;
    return ok;
  }

  // Bring-up check of the recorded frame: are its shaders, buffers and targets usable?
  void Validate(const FramePacket& f) {
    if (f.index - last_validated_ < 150) return;
    last_validated_ = f.index;
    uint32_t missing_vs = 0, missing_ps = 0, no_decl = 0, bad_ib16 = 0;
    std::set<uint32_t> rts;
    uint32_t prims[16] = {};
    for (const auto& d : f.draws) {
      prims[d.primitive & 15]++;
      if (!HaveShader(false, d.vs_hash)) {
        missing_vs++;
        if (d.vs_hash) NoteMissingAtDraw(fmt::format("vs_{:016X}", d.vs_hash));
      }
      if (!HaveShader(true, d.ps_hash)) {
        missing_ps++;
        if (d.ps_hash) NoteMissingAtDraw(fmt::format("ps_{:016X}", d.ps_hash));
        if (logged_missing_.insert(d.ps_hash).second && logged_missing_.size() <= 40)
          REXLOG_INFO("[native]   no SPIR-V for ps {:016X}", d.ps_hash);
      }
      no_decl += d.element_count == 0;
      // Inline (BeginIndexedVertices) indices carry their own size; index_size is 0 for them.
      if (d.indexed && !d.index32 && !d.inline_index_size && uint64_t(d.start + d.count) * 2 > d.index_size) {
        bad_ib16++;
        if (logged_bad_ib_++ < 12)
          REXLOG_INFO("[native]   ib16 out of range: start {} count {} base {} ib {:08X} size {} prim {} vs {:016X}",
                      d.start, d.count, d.base_vertex, d.index_address, d.index_size, d.primitive, d.vs_hash);
      }
      rts.insert(d.render_targets[0]);
    }
    REXLOG_INFO("[native] frame {}: {} draws ({} vs / {} ps without SPIR-V, {} without decl, {} ib16 out of "
                "range), {} clears, {} resolves, {} render targets, front {:08X}",
                f.index, f.draws.size(), missing_vs, missing_ps, no_decl, bad_ib16, f.clears.size(),
                f.resolves.size(), rts.size(), f.front_buffer);
    std::string ph;
    for (int i = 0; i < 16; i++)
      if (prims[i]) ph += fmt::format(" {}:{}", i, prims[i]);
    REXLOG_INFO("[native]   primitives{}", ph);
    if (logged_layouts_ < 3 && !f.resolves.empty()) {
      logged_layouts_++;
      const auto& r = f.resolves.back();
      std::string w;
      for (uint32_t x : r.dest_words) w += fmt::format("{:08X} ", x);
      REXLOG_INFO("[native]   resolve flags {:08X} rect {} ({},{})-({},{}) dest {:08X}: {}", r.flags, r.has_rect,
                  r.source_rect[0], r.source_rect[1], r.source_rect[2], r.source_rect[3], r.dest_texture, w);
    }
  }

  void ThreadMain() {
    NameThread("mgsv-record");
    PinToBigCores();
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);  // keep it on the performance cores
    if (!Init()) {
      {
        std::lock_guard lock(mutex_);
        failed_ = true;
      }
      space_cv_.notify_all();
      return;
    }
    uint64_t presented = 0;
    for (;;) {
      FramePacket frame;
      {
        std::unique_lock lock(mutex_);
        auto idle_start = std::chrono::steady_clock::now();
        render_state_ = 0;  // waiting for a frame
        cv_.wait(lock, [this] { return !queue_.empty(); });
        last_idle_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - idle_start).count();
        timing_.idle_sum += last_idle_ms_;
        frame = std::move(queue_.front());
        queue_.pop_front();
      }
      space_cv_.notify_one();
      render_frame_ = frame.index;
      render_state_ = 1;  // recording + presenting
      AbStep(presented);
      // MGSV: ordered here, before recording. A frame whose executed-buffer list never came (the
      // command processor stalled through a load) would lose all its worker draws, the world
      // vanishing for a frame: the previous image stays on screen instead.
      const bool ordered = OrderByExecution(frame);
      uint32_t workers = 0;
      for (const auto& c : frame.commands) workers += c.worker;
      if (!ordered && workers > 50) {
        static std::atomic<uint32_t> held{0};
        if (held.fetch_add(1) % 50 == 0)
          REXLOG_INFO("[native] frame {} held the previous image: no executed-buffer list ({} worker commands; {} held)",
                      frame.index, workers, held.load());
        ApplyFenceCopies(frame);
      } else if (PrepareSwapchain()) {
        Present(frame);
      } else {
        ApplyFenceCopies(frame);  // recycle snapshots for skipped frames too
      }
      AbRecord(presented);
      if (fence_released_ != frame.index + 1) FenceCopiesRecorded(frame.index);
      render_state_ = 2;
      {
        std::lock_guard lock(recorded_mutex_);
        recorded_through_ = frame.index + 1;  // its guest memory has been read
      }
      recorded_cv_.notify_all();
      {
        std::lock_guard lock(mutex_);
        Recycle(std::move(frame));
      }
      if (++presented % 300 == 0) {
        REXLOG_INFO("[native] presented {} frames (guest frame {}, dropped {}): record avg {:.2f} max {:.2f} ms, "
                    "wait for slot avg {:.2f} max {:.2f} ms",
                    presented, frame.index, dropped_.load(), timing_.record_sum / timing_.n, timing_.record_max,
                    timing_.gpu_sum / timing_.n, timing_.gpu_max);
        if (deferred_)
          REXLOG_INFO("[native]   record thread: replay busy {:.2f} ms per frame, render thread waited {:.2f} ms for it",
                      deferred_->TakeBusyMs() / timing_.n, timing_.replay_wait_sum / timing_.n);
        REXLOG_INFO("[native]   avg acquire {:.2f} submit {:.2f} present {:.2f} idle {:.2f} ms; per frame {:.0f} "
                    "render passes ({:.0f} load clears; not: {:.0f} in a pass, {:.0f} partial), {:.0f} barriers; submit thread busy {:.2f} ms; GPU frame {:.2f} ms, idle before {:.2f} ms",
                    timing_.acquire_sum / timing_.n, timing_.submit_sum / timing_.n,
                    timing_.present_sum / timing_.n, timing_.idle_sum / timing_.n,
                    double(plume::g_statRenderPasses) / timing_.n, double(plume::g_statLoadClears) / timing_.n,
                    double(plume::g_statClearsInPass) / timing_.n, double(plume::g_statClearsPartial) / timing_.n,
                    double(plume::g_statBarriers) / timing_.n,
                    submitter_.busy_us.exchange(0) / 1000.0 / timing_.n,
                    timing_.gpu_frames ? timing_.gpu_frame_sum / timing_.gpu_frames : 0.0,
                    timing_.gpu_frames ? timing_.gpu_gap_sum / timing_.gpu_frames : 0.0);
        // A very slow GPU frame (11-27, 13 mini: 200-265 ms a frame for 12 minutes, facing the sun at
        // sunset, against ~20 ms just before): one table of where it goes, at most three a run.
        if (const double slow = REXCVAR_GET(mgsv_native_slow_gpu_ms);
            slow > 0 && slow_gpu_tables_ < 3 && timing_.gpu_frames &&
            timing_.gpu_frame_sum / timing_.gpu_frames > slow) {
          slow_gpu_tables_++;
          REXLOG_INFO("[native] GPU frame over {:.0f} ms: timing the next 60 frames pass by pass", slow);
          backend_.SamplePassTimes(60);
        }
        plume::g_statRenderPasses = 0, plume::g_statBarriers = 0, plume::g_statLoadClears = 0;
        plume::g_statClearsInPass = 0, plume::g_statClearsPartial = 0;
        timing_ = {};
      }
    }
  }

  // --mgsv_native_ab=name=a|b: flips cvar `name` between a and b every 60 presented frames and
  // logs per-setting averages every 1200 frames (both settings see the same scenes; the first 8
  // frames after a flip are not counted).
  struct AbStats {
    double interval = 0, record = 0, record_cpu = 0, gpu = 0, idle = 0;
    uint32_t n = 0, gpu_n = 0;
    std::vector<float> intervals;  // per frame, for the median and the 90th percentile
    // What was recorded, per side: a change that should draw the same picture keeps these equal.
    uint64_t draws = 0, skipped = 0, passes = 0, barriers = 0, faults = 0, samples = 0, load_bytes = 0, store_bytes = 0;
    double game_cpu = 0;  // the game's render thread (our capture hooks run on it)
  };
  uint64_t ab_samples_before_ = 0, ab_load_before_ = 0, ab_store_before_ = 0;
  double ab_game_cpu_before_ = 0;
  uint32_t ab_passes_before_ = 0, ab_barriers_before_ = 0;
  uint64_t ab_faults_before_ = 0;
  AbStats ab_[2];
  int ab_phase_ = -1;  // -1: off or warming up
  int ab_slot_phase_[Backend::kFramesInFlight] = {-1, -1};
  std::string ab_spec_, ab_name_, ab_values_[2];
  struct AbMore {
    std::string name, values[2];
  };
  std::vector<AbMore> ab_more_;  // further settings flipped with the first
  std::chrono::steady_clock::time_point ab_last_;
  uint64_t ab_frames_ = 0;
  double last_record_ms_ = 0, last_record_cpu_ms_ = 0, last_idle_ms_ = 0;
  uint64_t fence_released_ = 0;  // frame index + 1 of the frame Present already released (early fence)
  void AbStep(uint64_t presented) {
    std::string spec = REXCVAR_GET(mgsv_native_ab);
    if (spec != ab_spec_) {
      for (const auto& more : ab_more_) rex::cvar::SetFlagByName(more.name, more.values[0]);
      if (!ab_name_.empty()) rex::cvar::SetFlagByName(ab_name_, ab_values_[0]);
      ab_spec_ = spec;
      ab_name_.clear();
      ab_more_.clear();
      ab_[0] = ab_[1] = {};
      ab_frames_ = 0;
      // "name=a|b", or several flipped together: "name=a|b;other=c|d" (the log line names the first).
      size_t at = 0;
      while (at < spec.size()) {
        size_t end = spec.find(';', at);
        if (end == std::string::npos) end = spec.size();
        const std::string one = spec.substr(at, end - at);
        at = end + 1;
        auto eq = one.find('='), bar = one.find('|');
        if (eq == std::string::npos || bar == std::string::npos || bar < eq) continue;
        if (ab_name_.empty()) {
          ab_name_ = one.substr(0, eq);
          ab_values_[0] = one.substr(eq + 1, bar - eq - 1);
          ab_values_[1] = one.substr(bar + 1);
        } else {
          ab_more_.push_back({one.substr(0, eq), {one.substr(eq + 1, bar - eq - 1), one.substr(bar + 1)}});
        }
        REXLOG_INFO("[native] A/B {}", one);
      }
    }
    ab_phase_ = -1;
    if (ab_name_.empty()) return;
    uint64_t k = ab_frames_++;
    int phase = int((k / 60) & 1);
    if (k % 60 == 0) {
      rex::cvar::SetFlagByName(ab_name_, ab_values_[phase]);
      for (const auto& more : ab_more_) rex::cvar::SetFlagByName(more.name, more.values[phase]);
    }
    if (k % 60 >= 8) ab_phase_ = phase;
    ab_passes_before_ = plume::g_statRenderPasses;
    ab_barriers_before_ = plume::g_statBarriers;
  }
  void AbRecord(uint64_t presented) {
    auto now = std::chrono::steady_clock::now();
    const uint64_t guard_faults = draw_guard::FaultsTotal();
    const uint64_t samples = SampleReads();
    const double game_cpu = GameRenderThreadCpuMs();
#if defined(__APPLE__)
    const uint64_t load_bytes = plume::g_statPassLoadBytes, store_bytes = plume::g_statPassStoreBytes;
#else
    const uint64_t load_bytes = 0, store_bytes = 0;
#endif
    if (ab_phase_ >= 0) {
      auto& a = ab_[ab_phase_];
      const double interval = std::chrono::duration<double, std::milli>(now - ab_last_).count();
      a.interval += interval;
      a.intervals.push_back(float(interval));
      a.idle += last_idle_ms_;
      a.record += last_record_ms_;
      a.record_cpu += last_record_cpu_ms_;
      a.n++;
      const Backend::FrameStats st = backend_.LastStats();
      a.draws += st.draws;
      a.skipped += st.skipped;
      a.passes += plume::g_statRenderPasses - ab_passes_before_;
      a.faults += guard_faults - ab_faults_before_;  // (the game's threads: since the last frame)
      a.samples += samples - ab_samples_before_;
      a.game_cpu += game_cpu - ab_game_cpu_before_;
      a.load_bytes += load_bytes - ab_load_before_;
      a.store_bytes += store_bytes - ab_store_before_;
      a.barriers += plume::g_statBarriers - ab_barriers_before_;
    }
    ab_last_ = now;
    ab_faults_before_ = guard_faults;
    ab_samples_before_ = samples;
    ab_game_cpu_before_ = game_cpu;
    ab_load_before_ = load_bytes, ab_store_before_ = store_bytes;
    if (!ab_name_.empty() && ab_frames_ % 1200 == 0 && ab_[0].n && ab_[1].n) {
      auto line = [](AbStats& a) {
        // "cpu": the render thread's own CPU time while recording (wall time on a loaded machine
        // is mostly waiting for a core). "idle": the render thread waiting for the game's next
        // frame. Median and 90th percentile of the frame time: steps of a display refresh show a
        // frame paced by something other than the work.
        std::sort(a.intervals.begin(), a.intervals.end());
        const float median = a.intervals[a.intervals.size() / 2], p90 = a.intervals[a.intervals.size() * 9 / 10];
        return fmt::format("{:.1f} fps (frame {:.2f} ms, median {:.1f}, p90 {:.1f}; record {:.2f}, cpu {:.2f}, idle {:.2f}, "
                           "GPU {:.2f}; per frame {:.1f} draws, {:.2f} skipped, {:.2f} passes, {:.2f} barriers, {:.1f} guard faults, {:.1f} samples, "
                           "game render thread {:.2f} ms cpu, passes load {:.1f} MB store {:.1f} MB)",
                           1000.0 * a.n / a.interval, a.interval / a.n, median, p90, a.record / a.n, a.record_cpu / a.n,
                           a.idle / a.n, a.gpu_n ? a.gpu / a.gpu_n : 0.0,
                           double(a.draws) / a.n, double(a.skipped) / a.n, double(a.passes) / a.n,
                           double(a.barriers) / a.n, double(a.faults) / a.n, double(a.samples) / a.n,
                           a.game_cpu / a.n, a.load_bytes / 1048576.0 / a.n, a.store_bytes / 1048576.0 / a.n);
      };
      REXLOG_INFO("[native] A/B {} = {}: {} | = {}: {}", ab_name_, ab_values_[0], line(ab_[0]), ab_values_[1],
                  line(ab_[1]));
      ab_[0] = ab_[1] = {};
    }
  }

  static inline std::atomic<bool> key_dump_{false}, key_shot_{false};  // F9 / F10 (window thread)
  std::string capture_dir_, capture_report_;
  uint32_t capture_w_ = 0, capture_h_ = 0;
  std::unique_ptr<plume::RenderTexture> capture_tex_[1];
  std::unique_ptr<plume::RenderFramebuffer> capture_fb_[1];
  std::unique_ptr<plume::RenderBuffer> capture_rb_[1];
  std::string readback_restore_;  // readback_resolve to restore after a shadow-mode F9 dump
  uint64_t readback_restore_at_ = 0;
  uint64_t native_dump_at_ = 0;  // guest frame to dump (F9; delayed in shadow mode)
  std::chrono::steady_clock::time_point last_present_{}, last_cache_save_{};
  uint32_t pipelines_since_save_ = 0;
  std::mutex mutex_;
  std::condition_variable cv_, space_cv_;  // frame queued / queue has room
  std::deque<FramePacket> queue_;
  std::vector<FramePacket> spare_;  // presented/dropped packets, emptied, for TakeSpare
  std::atomic<bool> started_{false}, failed_{false};
  std::atomic<uint64_t> last_noted_{0}, render_frame_{0};
  std::atomic<int> render_state_{0};
  std::mutex swap_mutex_, recorded_mutex_;
  std::condition_variable recorded_cv_;
  std::deque<uint64_t> guest_swaps_;
  uint64_t recorded_through_ = 0;  // guest frames below this have been recorded
  struct SwapWaitStats {
    uint32_t swaps = 0, waits = 0, timeouts = 0;
    double ms_sum = 0, ms_max = 0;
  } swap_wait_stats_;  // command processor thread only
  std::atomic<uint64_t> dropped_{0};
  std::chrono::steady_clock::time_point fps_since_ = std::chrono::steady_clock::now();
  uint32_t fps_frames_ = 0, fps_value_ = 0;
  bool vsync_ = true;  // the swap chain's current setting (the menu changes the cvar)
  struct Timing {  // render thread, per 300 presented frames
    double record_sum = 0, record_max = 0, gpu_sum = 0, gpu_max = 0;
    double gpu_frame_sum = 0, gpu_gap_sum = 0;
    uint32_t gpu_frames = 0;
    double acquire_sum = 0, submit_sum = 0, present_sum = 0, idle_sum = 0;
    double replay_wait_sum = 0;  // --mgsv_native_record_thread: the render thread waited for the replay
    uint32_t n = 0;
    void Add(double record, double gpu) {
      record_sum += record, gpu_sum += gpu, n++;
      record_max = std::max(record_max, record), gpu_max = std::max(gpu_max, gpu);
    }
  } timing_;
  uint32_t slow_gpu_tables_ = 0;  // --mgsv_native_slow_gpu_ms tables taken this run
  std::thread thread_;

  SDL_Window* window_ = nullptr;
  SDL_MetalView metal_view_ = nullptr;
  plume::RenderWindow render_window_ = {};
  // Auto HDR (--mgsv_native_hdr, read at start): the swap chain's format and the present's options.
  bool hdr_ = false;
  plume::RenderFormat swap_format_ = kSwapchainFormat;
  uint32_t PresentMode() const {
    return (REXCVAR_GET(mgsv_native_tv_look) ? Backend::kPresentTvLook : 0) | (hdr_ ? Backend::kPresentHdr : 0);
  }
  // Widescreen: the screen's shape while the game draws its world or its pause menu; 16:9 with the
  // blurred side bars for the logos, videos and loading screens (made for 16:9: they were
  // stretched), after a second without a world (no switching on the odd frame without one).
  int frames_without_world_ = 0;
  bool overlay169_shown_ = false;  // the widescreen 16:9 layer's bars are shown
  int overlay169_run_ = 0;  // frames in a row with (> 0) or without (< 0) such a layer
  float ShownAspect() {
    if ((backend_ok_ && backend_.SceneThisFrame()) || PauseMenuOpen()) frames_without_world_ = 0;
    else frames_without_world_ = std::min(frames_without_world_ + 1, 1000);
    return frames_without_world_ > 30 ? 16.0f / 9.0f : WidescreenAspect();
  }
  float PresentPeak() const {
    return hdr_ ? std::clamp(std::min(float(REXCVAR_GET(mgsv_native_hdr_peak)), display_hdr::Headroom()), 1.0f, 16.0f)
                : 1.0f;
  }
  static inline std::atomic<bool> ios_background_{false}, ios_drained_{false};
  std::unique_ptr<plume::RenderInterface> interface_;
  std::unique_ptr<plume::RenderDevice> device_;
  std::unique_ptr<plume::RenderCommandQueue> queue_cmd_;
  std::unique_ptr<plume::RenderSwapChain> swapchain_;
  double present_minimum_ = 0;  // seconds last set on the swap chain (--mgsv_native_metal_pacing)
  // Two list pairs per slot, used in turn: when a slot's fence has passed, the pair its frame used
  // is reset on resetter_ while the new frame records into the other pair (reset there last
  // time). vkResetCommandBuffer of a whole frame was ~4% of the render thread on the S23 FE.
  std::unique_ptr<plume::RenderCommandList> lists_[Backend::kFramesInFlight][2];
  std::unique_ptr<DeferredCommandList> deferred_;  // --mgsv_native_record_thread
  std::unique_ptr<plume::RenderCommandList> present_lists_[Backend::kFramesInFlight][2];  // window copy
  std::unique_ptr<plume::RenderCommandList> gen_lists_[Backend::kFramesInFlight][2];  // generated frame (PresentGenerated)
  std::unique_ptr<plume::RenderCommandSemaphore> gen_acquires_[Backend::kFramesInFlight];
  std::chrono::steady_clock::time_point framegen_last_;
  uint32_t generated_descriptor_ = 0;  // this frame's generated frame (PresentGenerated), 0: none
  uint32_t framegen_made_ = 0, framegen_skipped_ = 0;
  std::chrono::steady_clock::time_point framegen_logged_;
  // Record workers: the command lists of a frame's chunks after the first, per slot and pair like
  // lists_ (reset with them); chunk_used_ of them were recorded into.
  std::vector<std::unique_ptr<plume::RenderCommandList>> chunk_lists_[Backend::kFramesInFlight][2];
  uint32_t chunk_used_[Backend::kFramesInFlight][2] = {};
  int32_t worker_cores_ = 0;
  int pair_[Backend::kFramesInFlight] = {};
  std::atomic<int> resetting_[Backend::kFramesInFlight][2] = {};
  struct Resetter {
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::function<void()>> jobs;
    bool started = false;
    void Push(std::function<void()> job) {
      std::lock_guard lock(mutex);
      if (!started) {
        started = true;
        std::thread([this] {
          NameThread("mgsv-reset");
          for (;;) {
            std::function<void()> j;
            {
              std::unique_lock lock(mutex);
              cv.wait(lock, [this] { return !jobs.empty(); });
              j = std::move(jobs.front());
              jobs.pop_front();
            }
            j();
          }
        }).detach();
      }
      jobs.push_back(std::move(job));
      cv.notify_one();
    }
  } resetter_;
  std::unique_ptr<plume::RenderCommandFence> fences_[Backend::kFramesInFlight];
  std::unique_ptr<plume::RenderQueryPool> gpu_times_[Backend::kFramesInFlight];  // main list start / end
  bool gpu_timed_[Backend::kFramesInFlight] = {};
  uint64_t last_gpu_end_ = 0;
  std::unique_ptr<plume::RenderCommandSemaphore> acquires_[Backend::kFramesInFlight];
  bool in_flight_[Backend::kFramesInFlight] = {};
  uint32_t slot_ = 0;
  plume::RenderCommandList* list_ = nullptr;  // the slot being recorded
  std::vector<std::unique_ptr<plume::RenderCommandSemaphore>> release_;
  std::vector<std::unique_ptr<plume::RenderFramebuffer>> framebuffers_;

  Backend backend_;
  static constexpr uint32_t kShotW = 1280, kShotH = 720;
  uint32_t record_left_ = 0;  // logs/record_request: frames still to save
  // Flicker catcher (--mgsv_native_flicker_catch).
  std::unique_ptr<plume::RenderTexture> flick_tex_;
  std::unique_ptr<plume::RenderFramebuffer> flick_fb_;
  std::unique_ptr<plume::RenderBuffer> flick_rb_[Backend::kFramesInFlight];
  uint64_t flick_index_[Backend::kFramesInFlight] = {};
  bool flick_pending_[Backend::kFramesInFlight] = {};
  std::vector<uint8_t> flick_hist_grid_[2], flick_hist_rgb_[2];
  uint64_t flick_hist_index_[2] = {};
  uint32_t flick_hist_n_ = 0, flick_count_ = 0, flick_saved_ = 0;
  std::string flick_stats_[Backend::kFramesInFlight];
  std::vector<Backend::DrawNote> flick_notes_[Backend::kFramesInFlight], flick_hist_notes_[2];
  struct ReplayFrame {
    uint64_t index;
    std::vector<uint8_t> rgb;
    std::string stats;
  };
#if (defined(__APPLE__) && TARGET_OS_IPHONE)
  static constexpr size_t kReplayFrames = 45;  // 2.7 MB each: 1.5 s at 30 fps within a phone's memory
#else
  static constexpr size_t kReplayFrames = 150;  // 5 s at 30 fps (2.7 MB each)
#endif
  std::deque<ReplayFrame> replay_;
  plume::RenderTexture* swap_target_ = nullptr;
  uint32_t swap_image_ = 0;
  std::unique_ptr<plume::RenderBuffer> readback_;
  std::unique_ptr<plume::RenderBuffer> shot_readbacks_[Backend::kFramesInFlight];
  std::pair<int64_t, int> shot_pending_[Backend::kFramesInFlight] = {{-1, -1}, {-1, -1}};  // guest frame, A/B side
  std::unique_ptr<plume::RenderTexture> shot_tex_;
  std::unique_ptr<plume::RenderFramebuffer> shot_fb_;
  bool backend_ok_ = false;
  std::unordered_map<uint64_t, bool> have_shader_;
  uint64_t have_shader_generation_ = 0;
  std::set<uint64_t> logged_missing_;
  uint32_t logged_bad_ib_ = 0;
  uint64_t last_validated_ = 0;
  int logged_layouts_ = 0;
};

Renderer g_renderer;


}  // namespace

bool Active() { return REXCVAR_GET(mgsv_native) != "off"; }

static std::atomic<float> g_widescreen_aspect{16.0f / 9.0f};
float WidescreenAspect() { return g_widescreen_aspect.load(std::memory_order_relaxed); }
void SetWidescreenAspect(float aspect) { g_widescreen_aspect.store(aspect, std::memory_order_relaxed); }

void Submit(FramePacket&& frame) { g_renderer.Submit(std::move(frame)); }

void NoteGuestSwap(uint64_t frame_index) { g_renderer.NoteGuestSwap(frame_index); }

FramePacket TakeSpare() { return g_renderer.TakeSpare(); }

void RequestReplay() { Renderer::key_replay_ = true; }
void RequestCapture() { Renderer::key_capture_ = true; }
void SetPlayerPose(float x, float y, float z, float heading, int context) {
  Renderer::player_pose_.store({x, y, z, heading, context, true});
}
void DumpFromGuestFrame(uint64_t frame) { g_dump_from_guest.store(frame, std::memory_order_relaxed); }

}  // namespace mgsv::native

// Looked up by the SDK's D3D12 and Vulkan command processors (gpu_skip_rendering) and called at
// every swap they execute; see Renderer::NoteGuestSwap.
#define MGSV_EXPORT __attribute__((visibility("default")))  // exported by the link options
extern "C" MGSV_EXPORT void rex_skip_rendering_swap(uint64_t) {
  // MGSV: the command processor does not wait for the renderer here (the render thread waits for
  // the command processor's executed-buffer list instead, OrderByExecution).
  mgsv::native::PublishExecutedFrame();
}
