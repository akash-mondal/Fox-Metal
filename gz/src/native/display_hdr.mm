// mgsv - Auto HDR on Apple screens (see display_hdr.h). Built with ARC.
#include "display_hdr.h"

#import <QuartzCore/CAMetalLayer.h>
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#import <UIKit/UIKit.h>
#else
#import <AppKit/AppKit.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>

namespace mgsv::native::display_hdr {
namespace {
std::atomic<float> g_headroom{1.0f};
std::atomic<int64_t> g_asked_ms{0};

// Main thread: the screen the game is on (the main one; the window's own on macOS).
float ReadHeadroom() {
#if TARGET_OS_IPHONE
  if (@available(iOS 16.0, *)) return float(UIScreen.mainScreen.currentEDRHeadroom);
  return 1.0f;
#else
  NSScreen* screen = NSApp.mainWindow.screen ?: NSApp.keyWindow.screen ?: NSScreen.mainScreen;
  return screen ? float(screen.maximumExtendedDynamicRangeColorComponentValue) : 1.0f;
#endif
}
}  // namespace

bool ConfigureLayer(void* layer_ptr, bool hdr) {
  CAMetalLayer* layer = (__bridge CAMetalLayer*)layer_ptr;
  if (!layer) return false;
  if (@available(iOS 16.0, macOS 10.11, *)) {
    // (Layer properties may be set from the render thread: no wait on the main thread, which may
    // be waiting for the renderer's start.)
    CGColorSpaceRef space = CGColorSpaceCreateWithName(hdr ? kCGColorSpaceExtendedLinearSRGB : kCGColorSpaceSRGB);
    layer.wantsExtendedDynamicRangeContent = hdr;
    layer.colorspace = space;
    CGColorSpaceRelease(space);
    return true;
  }
  return false;
}

float MainScreenAspect() {
#if TARGET_OS_IPHONE
  const CGRect b = UIScreen.mainScreen.nativeBounds;
  return float(std::max(b.size.width, b.size.height) / std::max(1.0, std::min(b.size.width, b.size.height)));
#else
  NSScreen* screen = NSScreen.mainScreen;
  if (!screen || screen.frame.size.height <= 0) return 16.0f / 9.0f;
  // Below the notch of a MacBook's screen (fullscreen apps are: 3024x1964 shows 3024x1890, 16:10).
  double h = screen.frame.size.height;
  if (@available(macOS 12.0, *)) h -= screen.safeAreaInsets.top;
  return float(screen.frame.size.width / std::max(1.0, h));
#endif
}

float Headroom() {
  const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now().time_since_epoch()).count();
  int64_t asked = g_asked_ms.load(std::memory_order_relaxed);
  if (now - asked >= 500 && g_asked_ms.compare_exchange_strong(asked, now)) {
    dispatch_async(dispatch_get_main_queue(), ^{
      g_headroom.store(std::max(1.0f, ReadHeadroom()), std::memory_order_relaxed);
    });
  }
  return g_headroom.load(std::memory_order_relaxed);
}

}  // namespace mgsv::native::display_hdr
