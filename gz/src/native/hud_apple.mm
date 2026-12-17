// mgsv - the performance HUD's Apple readings (see hud.h). Built with ARC.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

// NSProcessInfo.thermalState: 0 nominal .. 3 critical.
extern "C" int mgsv_hud_thermal_state() { return int(NSProcessInfo.processInfo.thermalState); }

// Low Power Mode (iOS; macOS 12+ has it too): the system caps the CPU and GPU clocks.
extern "C" int mgsv_hud_low_power() {
  if (@available(iOS 9.0, macOS 12.0, *)) return NSProcessInfo.processInfo.lowPowerModeEnabled ? 1 : 0;
  return 0;
}

// Bytes the process has allocated on the Metal device (buffers, textures, heaps).
extern "C" unsigned long long mgsv_hud_metal_bytes() {
  static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  return device ? device.currentAllocatedSize : 0;
}
