// mgsv - SPIR-V to MSL for Plume's Metal backend.
//
// Every shader the renderer has is SPIR-V (the game's from XenosRecomp and dxc, the renderer's own
// from dxc at build time). On Metal they are translated by SPIRV-Cross when they are created, with
// the settings of Plume's spirv_cross_msl tool (push constants at buffer 8, descriptor set N at
// buffer N, Y flipped for Metal's clip space) plus what the game's shaders need: their texture and
// sampler heaps are unbounded arrays and their constants are read through GPU addresses, which take
// MSL 3.0 with tier-2 argument buffers in device memory.
//
// A shader with a precompiled metallib (metallib/<MetallibKey>.metallib, made on a Mac by
// tools/metal/make_metallibs.sh) is loaded from it instead: no translation or compile on the device.
// MGSV_MSL_TOOL: the translation alone, for that script's mgsv_msl tool.
#include "metal_shaders.h"

#ifndef MGSV_MSL_TOOL
#include <rex/logging.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <vector>

#include "paths.h"
#endif

#include <TargetConditionals.h>

#include <cstdlib>
#include <regex>
#include <sstream>

#include "spirv_msl.hpp"
#include "spirv_parser.hpp"

namespace mgsv::native {

bool g_metal = false;

namespace {

// Plume's Metal backend lays out a descriptor set's argument buffer with an entry for every id up
// to the last one used: SPIRV-Cross leaves out the ones a shader does not use, so they are filled
// in (as in Plume's spirv_cross_msl tool).
std::string PadDescriptorSets(const std::string& source) {
  static const std::regex id_regex("\\[\\[id\\((\\d+)\\)\\]\\]");
  std::stringstream result;
  std::istringstream in(source);
  std::string line;
  bool inside_set = false;
  int current_id = 0;
  while (std::getline(in, line)) {
    if (line.find("struct spvDescriptorSetBuffer") != std::string::npos) {
      inside_set = true;
      current_id = 0;
      result << line << '\n';
      std::getline(in, line);  // '{'
      result << line << '\n';
      continue;
    }
    if (inside_set) {
      if (line == "};") {
        inside_set = false;
      } else {
        std::smatch match;
        if (std::regex_search(line, match, id_regex)) {
          const int id = std::stoi(match[1].str());
          for (; current_id < id; current_id++)
            result << "\tconstant float* _PadResource" << current_id << " [[id(" << current_id << ")]];\n";
          current_id++;
        }
      }
    }
    result << line << '\n';
  }
  return result.str();
}

// The Xenos clamps of rsq/rcp results to +-FLT_MAX (XenosRecomp: clamp(rsqrt(abs(x)), FLT_MIN,
// FLT_MAX)) rely on infinities: rsq(0) clamps to FLT_MAX, which times 0 is 0. Under Metal's fast
// math (no infinities assumed) the clamp is dropped and the products reordered: NaN. The minimap's
// edge filter (ps BDD15BDA) then sampled at NaN wherever the map was flat: only road outlines were
// drawn, the map see-through (12-03). Shaders with such a clamp are compiled with IEEE math (the
// math_mode pragma, file scope) and precise::clamp; the others keep fast math.
std::string PreciseInfClamps(const std::string& source) {
  static const char* kMax = "3.4028234663852885981170418348452e+38";
  std::string out;
  out.reserve(source.size());
  size_t start = 0;
  while (start < source.size()) {
    size_t end = source.find('\n', start);
    if (end == std::string::npos) end = source.size();
    std::string line = source.substr(start, end - start);
    if (line.find(kMax) != std::string::npos)
      for (size_t at; (at = line.find("fast::clamp(")) != std::string::npos;) line.replace(at, 4, "precise");
    out += line;
    if (end < source.size()) out += '\n';
    start = end + 1;
  }
  static const bool fast = std::getenv("MGSV_MSL_FAST") != nullptr;  // (A/B: fast math everywhere)
  if (!fast && source.find(kMax) != std::string::npos) out.insert(0, "#pragma METAL fp math_mode(safe)\n");
  return out;
}

}  // namespace

// Bumped when the translation changes, so that metallibs built by an older one are not used.
constexpr uint8_t kMslVersion = 4;

uint64_t MetallibKey(const void* spirv, size_t size, const char* entry) {
  uint64_t h = 14695981039346656037ull;  // FNV-1a over the module and its entry point
  for (const uint8_t *p = static_cast<const uint8_t*>(spirv), *e = p + size; p != e; ++p) h = (h ^ *p) * 1099511628211ull;
  for (const char* c = entry; *c; ++c) h = (h ^ uint8_t(*c)) * 1099511628211ull;
  if (kMslVersion > 1) h = (h ^ kMslVersion) * 1099511628211ull;
  return h;
}

bool SpirvToMsl(const void* spirv, size_t size, const char* entry, std::string* msl, std::string* msl_entry,
                std::string* error) {
  try {
    spirv_cross::Parser parser(static_cast<const uint32_t*>(spirv), size / sizeof(uint32_t));
    parser.parse();
    spirv_cross::CompilerMSL compiler(std::move(parser.get_parsed_ir()));

    spirv_cross::CompilerMSL::Options options;
    options.msl_version = spirv_cross::CompilerMSL::Options::make_msl_version(3, 0);
    options.argument_buffers = true;
    options.argument_buffers_tier = spirv_cross::CompilerMSL::Options::ArgumentBuffersTier::Tier2;
    options.texture_buffer_native = true;
    options.enable_decoration_binding = true;
#if TARGET_OS_IPHONE || defined(MGSV_MSL_IOS)
    options.platform = spirv_cross::CompilerMSL::Options::iOS;
#endif
    compiler.set_msl_options(options);
    for (uint32_t set = 0; set < 8; set++) compiler.set_argument_buffer_device_address_space(set, true);

    for (spv::ExecutionModel stage : {spv::ExecutionModelVertex, spv::ExecutionModelFragment,
                                      spv::ExecutionModelGLCompute}) {
      spirv_cross::MSLResourceBinding binding;
      binding.stage = stage;
      binding.desc_set = spirv_cross::kPushConstDescSet;
      binding.binding = spirv_cross::kPushConstBinding;
      binding.msl_buffer = 8;  // Plume's PUSH_CONSTANTS_BINDING_INDEX
      compiler.add_msl_resource_binding(binding);
    }

    spirv_cross::CompilerGLSL::Options common;
    common.vertex.flip_vert_y = true;
    compiler.set_common_options(common);

    spv::ExecutionModel model = spv::ExecutionModelMax;
    for (const auto& e : compiler.get_entry_points_and_stages())
      if (e.name == entry) model = e.execution_model;
    if (model == spv::ExecutionModelMax) {
      *error = std::string("no entry point ") + entry;
      return false;
    }
    compiler.set_entry_point(entry, model);
    *msl = PreciseInfClamps(PadDescriptorSets(compiler.compile()));
    // Vertex shaders: no fast-math reassociation or FMA contraction. Fox draws terrain (and more)
    // in a depth prepass with one shader and again with depth EQUAL with another; Xenos computes
    // the position identically in both, but Metal's fast math fused them differently and the EQUAL
    // test failed in jagged patches (black holes in the ground where grass should be).
    // The position is also declared invariant (needs preserveInvariance in the compile options):
    // the prepass and EQUAL shaders evaluate z = c6.z*vz + c6.w*w through different code, and only
    // invariance makes Metal compute it the same way in both.
    if (model == spv::ExecutionModelVertex) {
      std::string head = "#pragma METAL fp contract(off)\n";
      if (msl->find("math_mode(safe)") == std::string::npos) head = "#pragma METAL fp math_mode(safe)\n" + head;
      msl->insert(0, head);
      for (size_t at = 0; (at = msl->find("[[position]]", at)) != std::string::npos; at += 22)
        msl->replace(at, 12, "[[position, invariant]]");
    }
    *msl_entry = compiler.get_cleansed_entry_point_name(entry, model);
    return true;
  } catch (const std::exception& e) {
    *error = e.what();
    return false;
  }
}

#ifndef MGSV_MSL_TOOL
namespace {

// metallib/ next to spirv_metal (iPhone: Documents, else the app bundle) or the executable.
const std::filesystem::path& MetallibDir() {
  static const std::filesystem::path dir = [] {
    std::error_code ec;
    std::filesystem::path d = ExeDir() / "metallib";
#if TARGET_OS_IPHONE
    if (!std::filesystem::is_directory(d, ec)) d = std::filesystem::path(DefaultSpirvDir()).parent_path() / "metallib";
#endif
    return d;
  }();
  return dir;
}

std::atomic<uint32_t> g_from_metallib{0}, g_translated{0};

void CountShader(bool from_metallib) {
  const uint32_t a = (from_metallib ? ++g_from_metallib : g_from_metallib.load());
  const uint32_t b = (from_metallib ? g_translated.load() : ++g_translated);
  if ((a + b) % 250 == 0)
    REXLOG_INFO("[metal] shaders: {} from metallib/, {} translated and compiled here", a, b);
}

}  // namespace

std::unique_ptr<plume::RenderShader> CreateShader(plume::RenderDevice* device, const void* spirv, size_t size,
                                                  const char* entry) {
  if (g_metal) {
    char name[40];
    std::snprintf(name, sizeof(name), "%016llX.metallib", (unsigned long long)MetallibKey(spirv, size, entry));
    if (std::ifstream f{MetallibDir() / name, std::ios::binary | std::ios::ate}) {
      std::vector<char> lib(size_t(f.tellg()));
      f.seekg(0);
      if (!lib.empty() && f.read(lib.data(), std::streamsize(lib.size()))) {
        CountShader(true);
        // No entry point name: the library's only function.
        return device->createShader(lib.data(), lib.size(), "", plume::RenderShaderFormat::METAL);
      }
    }
    CountShader(false);
    std::string msl, msl_entry, error;
    if (!SpirvToMsl(spirv, size, entry, &msl, &msl_entry, &error)) {
      REXLOG_ERROR("[metal] shader translation failed ({}): {}", entry, error);
      return nullptr;
    }
    return device->createShader(msl.data(), msl.size(), msl_entry.c_str(), plume::RenderShaderFormat::METAL);
  }
  return device->createShader(spirv, size, entry, plume::RenderShaderFormat::SPIRV);
}
#endif

}  // namespace mgsv::native
