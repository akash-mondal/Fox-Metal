// mgsv - SPIR-V to MSL for Plume's Metal backend (--mgsv_native_api=metal; metal_shaders.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include <plume_render_interface.h>

namespace mgsv::native {

// The native renderer runs on Plume's Metal backend (set before the device is created).
extern bool g_metal;

// Translates a SPIR-V module to MSL source (Plume's Metal backend compiles source it is given in
// place of a metallib). entry is the module's entry point; *msl_entry gets its name in the MSL.
bool SpirvToMsl(const void* spirv, size_t size, const char* entry, std::string* msl, std::string* msl_entry,
                std::string* error);
// Name of a module's precompiled metallib (<key>.metallib in metallib/, tools/metal/make_metallibs.sh).
uint64_t MetallibKey(const void* spirv, size_t size, const char* entry);

// device->createShader for a SPIR-V module, on either backend.
std::unique_ptr<plume::RenderShader> CreateShader(plume::RenderDevice* device, const void* spirv, size_t size,
                                                  const char* entry);

}  // namespace mgsv::native
