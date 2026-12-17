// mgsv_gz - iPhone platform glue (built only for iOS, gz/CMakeLists.txt MGSV_IOS).
//
// The game data, user data and shaders are copied into the app's Documents from the Mac
// (tools/ios/build_install.sh); the launch arguments come from Documents/args.txt (the SDK reads it,
// paths relative to Documents). This file has the small UIKit/Metal queries the native renderer
// asks for, and no-op stand-ins for the macOS-only window probes (present_probe.mm).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <UIKit/UIKit.h>

#include <algorithm>
#include <atomic>

#include "present_probe.h"

// NSProcessInfo.thermalState for the memory log line (native/capture.cpp): 0 nominal .. 3 critical.
extern "C" int mgsv_ios_thermal_state() { return int(NSProcessInfo.processInfo.thermalState); }

// iOS's own signals, for the log (native/capture.cpp): cb(0, state) when the thermal state changes,
// cb(1, 0) on a memory warning.
extern "C" void mgsv_ios_watch_system(void (*cb)(int kind, int value)) {
  static std::atomic<bool> once{false};
  if (once.exchange(true)) return;
  NSNotificationCenter* center = NSNotificationCenter.defaultCenter;
  [center addObserverForName:NSProcessInfoThermalStateDidChangeNotification object:nil queue:nil
                  usingBlock:^(NSNotification*) { cb(0, int(NSProcessInfo.processInfo.thermalState)); }];
  [center addObserverForName:UIApplicationDidReceiveMemoryWarningNotification object:nil queue:nil
                  usingBlock:^(NSNotification*) { cb(1, 0); }];
}

// Battery percent (-1 until known); *charging: on a charger. UIDevice belongs to the main thread:
// each call asks it for a fresh reading and returns the last one.
extern "C" int mgsv_ios_battery(int* charging) {
  static std::atomic<int> level{-1}, on_charger{0};
  dispatch_async(dispatch_get_main_queue(), ^{
    UIDevice* device = UIDevice.currentDevice;
    if (!device.batteryMonitoringEnabled) device.batteryMonitoringEnabled = YES;
    const float l = device.batteryLevel;
    level.store(l < 0 ? -1 : int(l * 100 + 0.5f), std::memory_order_relaxed);
    const UIDeviceBatteryState state = device.batteryState;
    on_charger.store(state == UIDeviceBatteryStateCharging || state == UIDeviceBatteryStateFull,
                     std::memory_order_relaxed);
  });
  if (charging) *charging = on_charger.load(std::memory_order_relaxed);
  return level.load(std::memory_order_relaxed);
}

// MGSV_IOS_CLEAR_METAL_CACHE (test, native/renderer.cpp): removes Metal's compiled-shader cache of
// this app (Library/Caches/.../com.apple.metal). Returns the bytes removed.
extern "C" long long mgsv_ios_clear_metal_cache() {
  NSFileManager* fm = NSFileManager.defaultManager;
  NSString* caches = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES).firstObject;
  if (!caches) return 0;
  NSMutableArray<NSString*>* found = [NSMutableArray array];
  NSDirectoryEnumerator* walk = [fm enumeratorAtPath:caches];
  for (NSString* rel in walk) {
    if (![rel.lastPathComponent isEqualToString:@"com.apple.metal"]) continue;
    [found addObject:[caches stringByAppendingPathComponent:rel]];
    [walk skipDescendants];
  }
  long long bytes = 0;
  for (NSString* dir in found) {
    for (NSString* rel in [fm enumeratorAtPath:dir])
      bytes += [[fm attributesOfItemAtPath:[dir stringByAppendingPathComponent:rel] error:nil] fileSize];
    [fm removeItemAtPath:dir error:nil];
  }
  return bytes;
}

// BC (DXT) textures sampled by this GPU (iOS 16.4+): otherwise native/textures.cpp decodes them.
extern "C" int mgsv_ios_supports_bc() {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  if (!device) return 0;
  if (@available(iOS 16.4, *)) return device.supportsBCTextureCompression ? 1 : 0;
  return 0;
}

// The screen in landscape, in pixels.
extern "C" void mgsv_ios_screen(float* w, float* h) {
  CGRect b = UIScreen.mainScreen.nativeBounds;
  *w = float(std::max(b.size.width, b.size.height));
  *h = float(std::min(b.size.width, b.size.height));
}

// The macOS window probes (present_probe.mm, AppKit) do nothing here.
extern "C" void MgsvPresentProbeInstall(void) {}
extern "C" void MgsvPresentProbeShutdown(void) {}
extern "C" void MgsvCaptureViewCreate(void) {}
extern "C" void MgsvCaptureViewUpdate(const void*, int, int, int) {}
