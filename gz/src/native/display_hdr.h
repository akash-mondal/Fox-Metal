// mgsv - Auto HDR on Apple screens (display_hdr.mm): the Metal layer in extended dynamic range, and
// how far above SDR white the screen can go right now.
#pragma once

namespace mgsv::native::display_hdr {

// The CAMetalLayer (an RGBA16Float swap chain) set to extended linear sRGB with EDR content, or back
// to plain sRGB. False: the layer or the OS cannot.
bool ConfigureLayer(void* layer, bool hdr);

// The screen's EDR headroom (its brightest value with SDR white at 1.0; 1.0 on an SDR screen or at
// full brightness on some). Cheap: a value the main thread refreshes twice a second.
float Headroom();

// The main screen's width over its height (macOS; widescreen's aspect ratio).
float MainScreenAspect();

}  // namespace mgsv::native::display_hdr
