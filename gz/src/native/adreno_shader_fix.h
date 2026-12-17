// mgsv - the uniform-buffer rewrite of the game's translated shaders for the iPhone, run by Build for
// iPhone (a C++ port of tools/shaders/ubo_constants.py).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mgsv::adreno {

// XenosRecomp HLSL: shader constants from uniform buffers (set 4) instead of buffer-device-address
// loads. Returns false (with *error) on a constant load it cannot map.
bool UboConstants(std::string& hlsl, std::string* error);

}  // namespace mgsv::adreno
