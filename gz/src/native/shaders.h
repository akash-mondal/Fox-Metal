// mgsv - Xenos shader capture (see shaders.cpp).

#pragma once

#include <cstdint>
#include <vector>

namespace mgsv::native {

// XenosRecomp cache key of the container a guest D3D shader object was created from, or 0.
uint64_t ShaderHash(uint32_t guest_object);
// MGSV: the declaration a vertex shader's own fetches describe (for draws that bind none); 0: none.
struct VertexElement;
uint32_t SynthesizedDecl(uint64_t vs_hash, VertexElement* out, uint32_t max);
// MGSV: the same from the microcode the GPU runs (Direct3D's patched variant, host-order dwords).
// MGSV: the vertex shader variant the GPU runs (patched fetches), compiled from the template container.
uint64_t VertexShaderVariant(uint64_t vs_hash, uint64_t gpu_hash, const std::vector<uint32_t>& gpu_ucode);
uint32_t DeclFromGpuUcode(uint64_t vs_hash, const std::vector<uint32_t>& ucode, VertexElement* out, uint32_t max);

// Xenia's key for the same shader (XXH3 of its raw microcode), for comparing with the emulator.
uint64_t ShaderUcodeHash(uint32_t guest_object);

// The float constant registers of its bank a shader reads, as runs of consecutive registers
// (small gaps merged), from xenia's ucode analysis. All 256 when it indexes them dynamically or
// the shader is unknown. Draws copy only these; `count` is one past the highest.
struct ConstantUse {
  struct Run {
    uint16_t first, count;
  };
  uint32_t count = 256;
  std::vector<Run> runs{{0, 256}};
  uint32_t texture_mask = ~0u;  // texture fetch constants (slots 0-31) the shader samples; all = unknown
  bool kills = true;            // it can discard pixels (kill instructions); true = unknown
  int16_t tiling = -1;          // float register of g_psTiling (predicated-tiling offset), -1 = none
};
const ConstantUse& ShaderConstants(uint32_t guest_object);

// Container hash of a created shader with this microcode hash, or 0 (diagnostics).
uint64_t ContainerForUcode(uint64_t ucode_hash);
uint32_t PixelFieldC(uint64_t ucode_hash);  // ~0u: unknown
// Texcoord usage indices the vertex shader fetches with a .yx swizzle (bit per index; 0 if unknown).
uint32_t VsSwappedTexcoords(uint64_t vs_hash);

}  // namespace mgsv::native
