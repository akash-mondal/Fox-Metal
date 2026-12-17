// mgsv - the uniform-buffer rewrite of the translated shaders (see adreno_shader_fix.h). It follows
// tools/shaders/ubo_constants.py step for step, so Build for iPhone produces the same shaders as
// tools/ios/make_spirv.sh.

#include "adreno_shader_fix.h"

#include <cstdlib>
#include <map>
#include <optional>
#include <regex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace mgsv::adreno {

//=== ubo_constants.py ============================================================================

namespace {

const char kDecls[] =
    "\nstruct XenosAluConstants { float4 c[256]; };\n"
    "struct XenosSharedConstants { uint4 u[112]; };\n"
    "[[vk::binding(0, 4)]] ConstantBuffer<XenosAluConstants> g_VSC;\n"
    "[[vk::binding(1, 4)]] ConstantBuffer<XenosAluConstants> g_PSC;\n"
    "[[vk::binding(2, 4)]] ConstantBuffer<XenosSharedConstants> g_SC;\n";

const char* Alu(const std::string& stage) { return stage == "Vertex" ? "g_VSC" : "g_PSC"; }

const char* Cast(const std::string& type) {
  if (type == "float") return "asfloat";
  if (type == "int") return "asint";
  return "";
}

std::string SharedWord(long off) {
  return "g_SC.u[" + std::to_string(off / 16) + "][" + std::to_string((off % 16) / 4) + "]";
}

// re.sub with a function, on one line.
template <typename F>
std::string Sub(const std::string& line, const std::regex& re, F&& fn) {
  std::string out;
  auto begin = std::sregex_iterator(line.begin(), line.end(), re), end = std::sregex_iterator();
  if (begin == end) return line;
  size_t last = 0;
  for (auto it = begin; it != end; ++it) {
    const std::smatch& m = *it;
    out.append(line, last, size_t(m.position(0)) - last);
    out += fn(m);
    last = size_t(m.position(0) + m.length(0));
  }
  out.append(line, last, std::string::npos);
  return out;
}

}  // namespace

bool UboConstants(std::string& hlsl, std::string* error) {
  static const std::regex kAlu(
      R"(vk::RawBufferLoad<float4>\(g_PushConstants\.(Vertex|Pixel)ShaderConstants \+ (\d+), 0x10\))");
  static const std::regex kAluIndexed(
      R"(vk::RawBufferLoad<float4>\(g_PushConstants\.(Vertex|Pixel)ShaderConstants \+ (\(.*?\)) \* 16, 0x10\))");
  static const std::regex kShared(
      R"(vk::RawBufferLoad<(uint|float|int)>\(g_PushConstants\.SharedConstants \+ (\d+)(?: \+ (\d+))?\))");
  static const std::regex kColorScale(
      R"(vk::RawBufferLoad<float4>\(g_PushConstants\.SharedConstants \+ (\d+) \+ \(INDEX\) \* 16\))");
  static const std::regex kLeftAlu(R"(RawBufferLoad<[^>]*>\(g_PushConstants\.(Vertex|Pixel)ShaderConstants)");
  static const std::regex kLeftShared(R"(RawBufferLoad<[^>]*>\(g_PushConstants\.SharedConstants \+ \d)");

  std::string out;
  out.reserve(hlsl.size());
  std::vector<std::string> left;
  size_t pos = 0;
  while (pos <= hlsl.size()) {
    size_t nl = hlsl.find('\n', pos);
    bool last = nl == std::string::npos;
    std::string line = hlsl.substr(pos, last ? std::string::npos : nl - pos);
    if (line.find("RawBufferLoad") != std::string::npos) {
      line = Sub(line, kAlu, [](const std::smatch& m) {
        return std::string(Alu(m[1])) + ".c[" + std::to_string(std::stol(m[2]) / 16) + "]";
      });
      line = Sub(line, kAluIndexed, [](const std::smatch& m) {
        return std::string(Alu(m[1])) + ".c[" + m[2].str() + "]";
      });
      line = Sub(line, kShared, [](const std::smatch& m) {
        long off = std::stol(m[2]) + (m[3].matched ? std::stol(m[3]) : 0);
        return std::string(Cast(m[1])) + "(" + SharedWord(off) + ")";
      });
      line = Sub(line, kColorScale, [](const std::smatch& m) {
        return "asfloat(g_SC.u[" + std::to_string(std::stol(m[1]) / 16) + " + (INDEX)])";
      });
    }
    // text.replace('(uint)(', '(')
    for (size_t p = 0; (p = line.find("(uint)(", p)) != std::string::npos;) line.replace(p, 7, "(");
    if (std::regex_search(line, kLeftAlu) || std::regex_search(line, kLeftShared)) {
      if (left.size() < 5) left.push_back(line);
    }
    out += line;
    if (last) break;
    out += '\n';
    pos = nl + 1;
  }
  if (!left.empty()) {
    if (error) {
      *error = "unmapped constant loads:";
      for (auto& l : left) *error += "\n" + l;
    }
    return false;
  }
  const std::string anchor = "[[vk::push_constant]] ConstantBuffer<PushConstants> g_PushConstants;";
  size_t a = out.find(anchor);
  if (a != std::string::npos && out.find("g_VSC;") == std::string::npos)
    out.insert(a + anchor.size(), std::string("\n") + kDecls);
  hlsl = std::move(out);
  return true;
}

}  // namespace mgsv::adreno
