// mgsv - Xenos shader capture: container -> hash, and guest shader object -> hash.
//
// The XDK shader create functions take a shader container (flags 0x102A11xx, then virtual and
// physical sizes) in r3 and return the new D3D shader object in r3. Each container is hashed
// the way XenosRecomp keys its shader cache (XXH3-64 over virtualSize + physicalSize bytes),
// so a guest shader object bound at draw time maps to its precompiled host shader.
// --mgsv_native_shader_dump=DIR also writes every container to DIR/<hash>.bin, which is the
// input for the offline XenosRecomp pass.

#include "shaders.h"
#include "vertex_layout.h"
#include "frame.h"
#include "shader_compiler.h"

#include <rex/cvar.h>
#include <rex/graphics/format/ucode.h>
#include <rex/kernel.h>
#include <rex/system.h>
#include <rex/hook.h>
#include <rex/logging.h>

#define XXH_FORCE_MEMORY_ACCESS 0  // memcpy reads: the default breaks type aliasing (see backend.cpp)
#define XXH_INLINE_ALL
#include <xxhash.h>

#include <atomic>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

REXCVAR_DEFINE_STRING(mgsv_native_shader_dump, "", "MGSV",
                      "Directory to dump every Xenos shader container the game creates");

// SDK (librexgpu): float constant registers a shader's ucode can read (256 if indexed).
extern "C" bool rex_shader_float_constant_bitmap(bool pixel, const uint32_t* ucode_dwords, uint32_t dword_count,
                                                 uint64_t out[4]);
// SDK (librexgpu): the texture fetch constants (0-31) the ucode samples.
extern "C" uint32_t rex_shader_texture_fetch_mask(bool pixel, const uint32_t* ucode_dwords, uint32_t dword_count);

namespace mgsv::native {
namespace {

uint32_t be32(const uint8_t* p) { return uint32_t(p[0]) << 24 | p[1] << 16 | p[2] << 8 | p[3]; }

std::mutex g_mutex;
std::unordered_map<uint32_t, uint64_t> g_object_hash;  // guest shader object -> container hash
std::unordered_map<uint32_t, uint64_t> g_object_ucode_hash;  // -> microcode hash (Xenia's key)
std::unordered_map<uint32_t, const ConstantUse*> g_object_consts;  // -> float constant registers it reads
// Interned by microcode hash and never freed: lookups hand out plain pointers.
std::unordered_map<uint64_t, std::unique_ptr<ConstantUse>> g_constant_uses;
const ConstantUse g_all_constants;

// The microcode (big-endian dwords) has a kill instruction (as xenia's Shader::kills_pixels): the
// control flow's exec clauses, their ALU instructions' vector (kKill*) and scalar (kKills*) opcodes.
bool UcodeKills(const uint8_t* ucode, uint32_t dwords) {
  using namespace rex::graphics::ucode;
  std::vector<uint32_t> d(dwords);
  for (uint32_t i = 0; i < dwords; i++) d[i] = be32(ucode + 4 * i);
  uint32_t bound = dwords / 3;
  std::vector<ControlFlowExecInstruction> execs;
  for (uint32_t i = 0; i < bound; i++) {
    ControlFlowInstruction cf[2];
    UnpackControlFlowInstructions(d.data() + i * 3, cf);
    for (const auto& c : cf)
      if (IsControlFlowOpcodeExec(c.opcode())) {
        bound = std::min(bound, c.exec.address());
        execs.push_back(c.exec);
      }
  }
  for (const auto& e : execs)
    for (uint32_t k = 0; k < e.count(); k++) {
      if ((e.sequence() >> (2 * k)) & 1) continue;  // a fetch
      const uint32_t at = (e.address() + k) * 3;
      if (at + 3 > dwords) return true;
      const auto& alu = *reinterpret_cast<const AluInstruction*>(&d[at]);
      const uint32_t v = uint32_t(alu.vector_opcode()), s = uint32_t(alu.scalar_opcode());
      if ((v >= 24 && v <= 27) || (s >= 35 && s <= 39)) return true;
    }
  return false;
}

const ConstantUse* MakeConstantUse(bool pixel, const uint8_t* ucode, uint32_t size, uint64_t ucode_hash) {
  // MGSV_ALL_CONSTANTS=1 (diagnostic): every shader gets all 256 float constants copied.
  static const bool all = std::getenv("MGSV_ALL_CONSTANTS") != nullptr;
  if (all) return &g_all_constants;
  auto& slot = g_constant_uses[ucode_hash ^ (pixel ? 1 : 0)];
  if (slot) return slot.get();
  uint64_t bits[4];
  auto use = std::make_unique<ConstantUse>();
  if (size >= 4 && rex_shader_float_constant_bitmap(pixel, reinterpret_cast<const uint32_t*>(ucode), size / 4, bits)) {
    use->runs.clear();
    use->count = 0;
    for (uint32_t r = 0; r < 256; r++) {
      if (!((bits[r >> 6] >> (r & 63)) & 1)) continue;
      // Gaps of up to 2 registers are copied too: fewer, longer copies.
      if (!use->runs.empty() && r - (use->runs.back().first + use->runs.back().count) <= 2)
        use->runs.back().count = uint16_t(r + 1 - use->runs.back().first);
      else
        use->runs.push_back({uint16_t(r), 1});
      use->count = r + 1;
    }
  }
  if (size >= 4)
    use->texture_mask = rex_shader_texture_fetch_mask(pixel, reinterpret_cast<const uint32_t*>(ucode), size / 4);
  if (size >= 12) use->kills = UcodeKills(ucode, size / 4);
  slot = std::move(use);
  return slot.get();
}
std::unordered_map<uint64_t, uint64_t> g_ucode_container;  // microcode hash -> container hash
std::unordered_map<uint64_t, uint32_t> g_ps_fieldc;  // pixel microcode hash -> header fieldC (vPos register)
std::atomic<uint32_t> g_created{0}, g_dumped{0};
// Bumped by every create: invalidates the per-thread lookup caches below.
std::atomic<uint32_t> g_generation{1};

// Draws look up the same few shader objects thousands of times a frame; a mutex + map lookup
// per call (three per draw) showed up in the game thread's profile.
struct CachedLookup {
  uint32_t object = 0, generation = 0;
  uint64_t hash = 0, ucode_hash = 0;
  const ConstantUse* consts = nullptr;
};
const CachedLookup& Lookup(uint32_t guest_object) {
  thread_local CachedLookup cache[64];
  CachedLookup& e = cache[(guest_object >> 4) & 63];
  uint32_t generation = g_generation.load(std::memory_order_acquire);
  if (e.object == guest_object && e.generation == generation) return e;
  std::lock_guard lock(g_mutex);
  auto it = g_object_hash.find(guest_object);
  auto ut = g_object_ucode_hash.find(guest_object);
  auto ct = g_object_consts.find(guest_object);
  e = {guest_object, generation, it == g_object_hash.end() ? 0 : it->second,
       ut == g_object_ucode_hash.end() ? 0 : ut->second, ct == g_object_consts.end() ? &g_all_constants : ct->second};
  return e;
}

// MGSV: vertex declarations synthesized from a vertex shader's own fetch instructions, for draws
// that bind none (Fox Engine draws with only an FVF: Direct3D leaves those shaders unpatched, so the
// container's fetches describe the vertex layout). Keyed by container hash.
std::mutex g_synth_mutex;
std::unordered_map<uint64_t, std::vector<VertexElement>> g_synth_decls;
uint32_t DeclTypeForFetch(uint32_t format, bool is_signed, bool integer);
struct FetchUse { uint32_t address, usage, index; };
std::unordered_map<uint64_t, std::vector<FetchUse>> g_fetch_tables;
// Texcoord slots each vertex shader fetches with a .yx destination swizzle (bit = usage index).
std::unordered_map<uint64_t, uint32_t> g_vs_yx_texcoords;  // container hash -> fetch addresses, usages
// Vertex shader containers (for variants with the microcode the GPU runs), with their microcode's place.
struct VsContainer { std::vector<uint8_t> bytes; uint32_t ucode_offset, ucode_size; };
std::unordered_map<uint64_t, VsContainer> g_vs_containers;
std::unordered_map<uint64_t, uint64_t> g_vs_variants;  // (container hash ^ GPU microcode hash) -> variant hash

// Elements from fetch instructions (`word(i)` = microcode dword i, host order) at the table's addresses.
template <class W>
std::vector<VertexElement> ElementsFromFetches(const std::vector<FetchUse>& fetches, uint32_t dwords, W word) {
  std::vector<VertexElement> out;
  uint32_t full_const = 0;
  bool have_full = false;
  for (const auto& fe : fetches) {
    if (3 * fe.address + 3 > dwords) continue;
    const uint32_t d0 = word(3 * fe.address), d1 = word(3 * fe.address + 1), d2 = word(3 * fe.address + 2);
    const bool mini = (d1 >> 30) & 1;
    if (!mini) full_const = ((d0 >> 20) & 0x1F) * 3 + ((d0 >> 25) & 0x3), have_full = true;
    if (!have_full) continue;
    const uint32_t format = (d1 >> 16) & 0x3F;
    const bool is_signed = (d1 >> 12) & 1, integer = (d1 >> 13) & 1;
    const int32_t offset = int32_t(d2 << 1) >> 9;
    const uint32_t type = DeclTypeForFetch(format, is_signed, integer);
    if (type == vertex_layout::kUnused || full_const > 95) continue;
    if (std::any_of(out.begin(), out.end(), [&](const VertexElement& e) { return e.usage == fe.usage && e.usage_index == fe.index; }))
      continue;
    out.push_back({uint16_t(95 - full_const), uint16_t(std::max(0, offset) * 4), type, 0, uint8_t(fe.usage), uint8_t(fe.index), 0});
  }
  return out;
}

uint32_t DeclTypeForFetch(uint32_t format, bool is_signed, bool integer) {
  namespace vl = vertex_layout;
  switch (format) {
    case 6: return integer ? vl::kUByte4 : vl::kUByte4N;            // 8_8_8_8
    case 7: return integer ? vl::kUDec3 : vl::kDec4N;               // 2_10_10_10
    case 16: return vl::kDec3N_2;                                   // 10_11_11
    case 25: return integer ? vl::kShort2 : is_signed ? vl::kShort2N : vl::kUShort2N;  // 16_16
    case 26: return integer ? vl::kShort4 : is_signed ? vl::kShort4N : vl::kUShort4N;  // 16_16_16_16
    case 31: return vl::kFloat16_2;
    case 32: return vl::kFloat16_4;
    case 33: return vl::kUInt1;
    case 36: return vl::kFloat1;
    case 37: return vl::kFloat2;
    case 38: return vl::kFloat4;
    case 57: return vl::kFloat3;
    default: return vl::kUnused;
  }
}


// A texcoord fetch whose 16-bit pair Direct3D transposed: the fetch's second dword (destination
// swizzle in bits 0-11, 3 bits per destination component, 7 = not written; format in bits 16-21).
// .xy = .yx always counts. A pair written elsewhere (.zw = .yx, .yz = .yx: two or three UV sets
// packed in one register) counts when the fetch is a patched one (format k_16_16 25 or
// k_16_16_FLOAT 31): every patched pair fetch in the cache is .yx against its template, wherever
// it is written. Templates (format 0) are read with the game's declaration, in memory order, and
// their own swizzle stands: 12-17 matching them as well (any first-two pair, no format test) is
// the likely cause of the garbled credits and striped cage bars seen then.
// Checked 12-17 with these fetches flipped in the 52 cached shaders that have them: the cage plate
// reads "-3166"/"-2457", the helmets get their white shell, blue band and "A 03"/"A 16" strips,
// credits and bars stay right through the first 430 s of the intro.
static bool SwappedPair(uint32_t word) {
  const uint32_t swz = word & 0xFFF;
  if ((swz & 7) == 1 && ((swz >> 3) & 7) == 0) return true;
  const uint32_t format = (word >> 16) & 0x3F;
  if (format != 25 && format != 31) return false;
  int first = -1, second = -1;
  for (int k = 0; k < 4; k++) {
    const uint32_t sel = (swz >> (3 * k)) & 7;
    if (sel == 7) continue;
    (first < 0 ? first : second) = int(sel);
    if (second >= 0) break;
  }
  return first == 1 && second == 0;
}

void SynthesizeDecl(const uint8_t* c, uint32_t size, uint64_t hash) {
  const uint32_t header = be32(c + 0x18);               // ShaderContainer::shaderOffset
  if (header + 36 > size) return;
  const uint8_t* sh = c + header;                       // VertexShader
  const uint32_t ucode = be32(c + 4) + be32(sh);        // virtualSize + physicalOffset
  const uint32_t ucode_size = be32(sh + 4);
  const uint32_t field18 = be32(sh + 24), count = be32(sh + 28);
  if (count > 32 || header + 36 + 4 * (field18 + count) > size || ucode + ucode_size > size) return;
  std::vector<FetchUse> fetches;
  for (uint32_t i = 0; i < count; i++) {
    const uint32_t v = be32(sh + 36 + 4 * (field18 + i));
    fetches.push_back({v & 0xFFF, (v >> 12) & 0xF, (v >> 16) & 0xF});
  }
  std::sort(fetches.begin(), fetches.end(), [](const FetchUse& a, const FetchUse& b) { return a.address < b.address; });
  // (template fetches have format 0 until Direct3D patches them: then nothing comes out here)
  auto out = ElementsFromFetches(fetches, ucode_size / 4, [&](uint32_t i) { return be32(c + ucode + 4 * i); });
  // MGSV: texcoords fetched with a .yx destination swizzle (vfetch dword 1 bits 0-11, 3 bits per
  // component: x from source y, y from source x). The 360 compiler emits it for 16-bit pairs in
  // 8in32 streams; our repack keeps the pair in memory order, so those fetches came out transposed
  // (mirrored face textures). Shaders that fetch .xy (the UI text) must not be swapped.
  uint32_t yx = 0;
  for (const auto& fe : fetches) {
    if (fe.usage != vertex_layout::kTexCoord || fe.index >= 32 || 3 * fe.address + 2 > ucode_size / 4) continue;
    if (SwappedPair(be32(c + ucode + 4 * (3 * fe.address + 1)))) yx |= 1u << fe.index;
  }
  std::lock_guard lock(g_synth_mutex);
  g_vs_yx_texcoords[hash] = yx;
  g_fetch_tables[hash] = std::move(fetches);
  g_synth_decls[hash] = std::move(out);
  g_vs_containers[hash] = {std::vector<uint8_t>(c, c + size), ucode, ucode_size};
}

// Float register a constant is bound to, by name, from the container's D3DX constant table; -1 if absent.
static int FloatRegisterNamed(const uint8_t* c, uint32_t size, const char* name) {
  const uint32_t table = be32(c + 0x10);  // ShaderContainer::constantTableOffset (+4: size word)
  if (!table || table + 4 + 28 > size) return -1;
  const uint8_t* t = c + table + 4;
  const uint32_t limit = size - (table + 4);
  const uint32_t count = be32(t + 12), info = be32(t + 16);
  if (count > 4096 || info + 20ull * count > limit) return -1;
  const size_t len = std::strlen(name);
  for (uint32_t i = 0; i < count; i++) {
    const uint8_t* e = t + info + 20 * i;
    const uint32_t n = be32(e);
    if (n + len + 1 > limit || std::memcmp(t + n, name, len + 1) != 0) continue;
    if (((e[4] << 8) | e[5]) != 2) return -1;  // RegisterSet Float4
    return (e[6] << 8) | e[7];
  }
  return -1;
}

void OnCreate(const uint8_t* base, uint32_t container, uint32_t object, bool pixel) {
  if (!object || !container) return;
  const uint8_t* c = REX_KERNEL_MEMORY()->TranslateVirtual(container);
  uint32_t flags = be32(c), size = be32(c + 4) + be32(c + 8);
  if ((flags & 0xFFFFFF00) != 0x102A1100 || size > (16u << 20)) return;
  uint64_t hash = XXH3_64bits(c, size);
  // Xenia keys shaders by XXH3 of the raw (big-endian) microcode: the container's physical part,
  // located by the shader header (physical offset, size) at container + shaderOffset.
  uint32_t header = be32(c + 0x18);
  uint32_t ucode_offset = be32(c + 4) + be32(c + header), ucode_size = be32(c + header + 4);
  uint64_t ucode_hash = ucode_offset + ucode_size <= size ? XXH3_64bits(c + ucode_offset, ucode_size) : 0;
  {
    std::lock_guard lock(g_mutex);
    g_object_hash[object] = hash;
    g_object_ucode_hash[object] = ucode_hash;
    g_object_consts[object] = ucode_offset + ucode_size <= size
                                  ? MakeConstantUse(pixel, c + ucode_offset, ucode_size, ucode_hash)
                                  : &g_all_constants;
    if (pixel && ucode_offset + ucode_size <= size) {
      // Predicated tiling: Fox offsets screen-space reads by the tile origin in g_psTiling.
      // Native renders the whole screen at once, so that offset is zeroed per draw (capture.cpp).
      const int tiling = FloatRegisterNamed(c, size, "g_psTiling");
      if (tiling >= 0 && tiling < 256 && g_object_consts[object] != &g_all_constants)
        const_cast<ConstantUse*>(g_object_consts[object])->tiling = int16_t(tiling);
    }
    g_ucode_container[ucode_hash] = hash;
    if (pixel && header + 0x10 <= size) g_ps_fieldc[ucode_hash] = be32(c + header + 0xC);
    g_generation.fetch_add(1, std::memory_order_release);
  }
  OnShaderCreated(c, size, hash, pixel);
  if (!pixel) SynthesizeDecl(c, size, hash);
  uint32_t created = g_created.fetch_add(1, std::memory_order_relaxed);
  if (created < 4) {
    // Layout discovery: which object field points at the (physical) microcode copy?
    const uint8_t* phys = c + be32(c + 4);
    auto* mem = REX_KERNEL_MEMORY();
    const uint8_t* obj = mem->TranslateVirtual(object);
    for (uint32_t off = 0; off < 872; off += 4) {
      uint32_t v = be32(obj + off);
      if (v < 0x1000) continue;
      const uint8_t* cand = (v >= 0x80000000) ? mem->TranslateVirtual(v) : mem->TranslatePhysical(v);
      if (v < 0x20000000 || v >= 0xA0000000) {
        if (std::memcmp(cand, phys, 32) == 0)
          REXLOG_INFO("[native-probe] {} obj {:08X}: microcode ptr at +{} = {:08X} (phys size {})",
                      pixel ? "ps" : "vs", object, off, v, be32(c + 8));
      }
    }
  }
  const std::string& dir = REXCVAR_GET(mgsv_native_shader_dump);
  if (dir.empty()) return;
  auto path = std::filesystem::path(dir) / fmt::format("{}_{:016X}.bin", pixel ? "ps" : "vs", hash);
  std::error_code ec;
  if (std::filesystem::exists(path, ec)) return;
  std::filesystem::create_directories(dir, ec);
  if (FILE* f = std::fopen(path.string().c_str(), "wb")) {
    std::fwrite(c, 1, size, f);
    std::fclose(f);
    uint32_t n = g_dumped.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n % 250 == 0) REXLOG_INFO("[native] dumped {} shader containers", n);
  }
}

}  // namespace

uint64_t ShaderHash(uint32_t guest_object) { return Lookup(guest_object).hash; }

uint32_t DeclFromGpuUcode(uint64_t vs_hash, const std::vector<uint32_t>& ucode, VertexElement* out, uint32_t max) {
  std::vector<FetchUse> table;
  {
    std::lock_guard lock(g_synth_mutex);
    auto it = g_fetch_tables.find(vs_hash);
    if (it == g_fetch_tables.end()) return 0;
    table = it->second;
  }
  auto elements = ElementsFromFetches(table, uint32_t(ucode.size()), [&](uint32_t i) { return ucode[i]; });
  const uint32_t n = std::min<uint32_t>(max, uint32_t(elements.size()));
  std::copy_n(elements.begin(), n, out);
  return n;
}

// The vertex shader as the GPU runs it: Direct3D patches fetch instructions (format, stride, stream,
// swizzle) per declaration; the template container with the GPU's microcode, compiled like any
// other shader. Returns the variant's hash (vs_hash when nothing differs, 0 when not possible).
uint64_t VertexShaderVariant(uint64_t vs_hash, uint64_t gpu_hash, const std::vector<uint32_t>& gpu_ucode) {
  std::vector<uint8_t> bytes;
  uint32_t at = 0;
  {
    std::lock_guard lock(g_synth_mutex);
    const uint64_t key = vs_hash ^ (gpu_hash * 0x9E3779B97F4A7C15ull);
    if (auto v = g_vs_variants.find(key); v != g_vs_variants.end()) return v->second;
    auto it = g_vs_containers.find(vs_hash);
    if (it == g_vs_containers.end() || gpu_ucode.size() * 4 != it->second.ucode_size) {
      g_vs_variants[key] = 0;
      return 0;
    }
    bytes = it->second.bytes;
    at = it->second.ucode_offset;
    for (size_t i = 0; i < gpu_ucode.size(); i++) {
      const uint32_t w = __builtin_bswap32(gpu_ucode[i]);
      std::memcpy(bytes.data() + at + 4 * i, &w, 4);
    }
    uint64_t variant = XXH3_64bits(bytes.data(), bytes.size());
    if (variant == vs_hash) {
      g_vs_variants[key] = vs_hash;
      return vs_hash;
    }
    g_vs_variants[key] = variant;
    g_fetch_tables[variant] = g_fetch_tables[vs_hash];
    {  // Direct3D's patch rewrites the texcoord swizzles too (face/hair: FC8 .xy -> FC1 .yx): read
       // the variant's own fetch words, not the template's (whose mask was 0: transposed UVs).
      uint32_t yx = 0;
      for (const auto& fe : g_fetch_tables[vs_hash]) {
        if (fe.usage != vertex_layout::kTexCoord || fe.index >= 32 || 3 * fe.address + 2 > gpu_ucode.size()) continue;
        if (SwappedPair(gpu_ucode[3 * fe.address + 1])) yx |= 1u << fe.index;
      }
      g_vs_yx_texcoords[variant] = yx;
    }
    g_vs_containers[variant] = {bytes, at, it->second.ucode_size};
    static int logged = 0;
    if (logged++ < 8)
      REXLOG_INFO("[native] vertex shader {:016X}: Direct3D's patched variant {:016X} (from the GPU)", vs_hash, variant);
    vs_hash = variant;
  }
  OnShaderCreated(bytes.data(), bytes.size(), vs_hash, false);
  return vs_hash;
}

uint32_t SynthesizedDecl(uint64_t vs_hash, VertexElement* out, uint32_t max) {
  std::lock_guard lock(g_synth_mutex);
  auto it = g_synth_decls.find(vs_hash);
  if (it == g_synth_decls.end()) return 0;
  const uint32_t n = std::min<uint32_t>(max, uint32_t(it->second.size()));
  std::copy_n(it->second.begin(), n, out);
  return n;
}

uint64_t ShaderUcodeHash(uint32_t guest_object) { return Lookup(guest_object).ucode_hash; }

const ConstantUse& ShaderConstants(uint32_t guest_object) { return *Lookup(guest_object).consts; }

uint32_t PixelFieldC(uint64_t ucode_hash) {
  std::lock_guard lock(g_mutex);
  auto it = g_ps_fieldc.find(ucode_hash);
  return it == g_ps_fieldc.end() ? ~0u : it->second;
}

uint64_t ContainerForUcode(uint64_t ucode_hash) {
  std::lock_guard lock(g_mutex);
  auto it = g_ucode_container.find(ucode_hash);
  return it == g_ucode_container.end() ? 0 : it->second;
}

}  // namespace mgsv::native

#if !MGSV_NO_SHADER_HOOKS
// Shader create functions (which one is vertex vs pixel is confirmed from the dumped
// containers; the guess follows the call order in the game's program loader).
REX_EXTERN(__imp__sub_82E27930);
REX_HOOK_RAW(sub_82E27930) {
  uint32_t container = ctx.r3.u32;
  __imp__sub_82E27930(ctx, base);
  mgsv::native::OnCreate(base, container, ctx.r3.u32, false);
}

REX_EXTERN(__imp__sub_82E27708);
REX_HOOK_RAW(sub_82E27708) {
  uint32_t container = ctx.r3.u32;
  __imp__sub_82E27708(ctx, base);
  mgsv::native::OnCreate(base, container, ctx.r3.u32, true);
}

// Fox Engine builds its shader objects itself (not through Create*Shader): sub_832FA550(vs container,
// ps container) sizes them (sub_82E26C30 fills {container, object size, microcode, microcode size}),
// then sub_832F9F00(program, vs info) initialises the vertex shader object at program+12 and
// sub_832F9F68(program, ps info, vs info) the pixel shader object at program+16.
namespace {
inline uint32_t GuestLoad32(const uint8_t* base, uint32_t a) {
  uint32_t v;
  std::memcpy(&v, base + a, 4);
  return __builtin_bswap32(v);
}
}  // namespace
REX_EXTERN(__imp__sub_832F9F00);
REX_HOOK_RAW(sub_832F9F00) {
  uint32_t program = ctx.r3.u32, info = ctx.r4.u32;
  __imp__sub_832F9F00(ctx, base);
  if (program && info)
    mgsv::native::OnCreate(base, GuestLoad32(base, info), GuestLoad32(base, program + 12), false);
}

REX_EXTERN(__imp__sub_832F9F68);
REX_HOOK_RAW(sub_832F9F68) {
  uint32_t program = ctx.r3.u32, info = ctx.r4.u32;
  __imp__sub_832F9F68(ctx, base);
  if (program && info)
    mgsv::native::OnCreate(base, GuestLoad32(base, info), GuestLoad32(base, program + 16), true);
}

#endif  // MGSV_NO_SHADER_HOOKS

namespace mgsv::native {
uint32_t VsSwappedTexcoords(uint64_t vs_hash) {
  std::lock_guard lock(g_synth_mutex);
  auto it = g_vs_yx_texcoords.find(vs_hash);
  return it == g_vs_yx_texcoords.end() ? 0 : it->second;
}
}  // namespace mgsv::native
