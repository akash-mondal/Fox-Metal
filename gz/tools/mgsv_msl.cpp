// mgsv_msl <in.spv> <entry> <out.metal>: the MSL the renderer would translate the module to on Metal
// (metal_shaders.cpp); prints the module's metallib name (tools/metal/make_metallibs.sh).
// Built with -DMGSV_MSL_TOOL, plus -DMGSV_MSL_IOS for the iPhone's MSL.
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>

#include "../src/native/metal_shaders.h"

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: mgsv_msl <in.spv> <entry> <out.metal>\n");
    return 2;
  }
  std::ifstream in(argv[1], std::ios::binary);
  std::vector<char> spirv((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::string msl, msl_entry, error;
  if (spirv.empty() || !mgsv::native::SpirvToMsl(spirv.data(), spirv.size(), argv[2], &msl, &msl_entry, &error)) {
    std::fprintf(stderr, "%s: %s\n", argv[1], error.c_str());
    return 1;
  }
  std::ofstream(argv[3], std::ios::binary) << msl;
  std::printf("%016llX\n", (unsigned long long)mgsv::native::MetallibKey(spirv.data(), spirv.size(), argv[2]));
  return 0;
}
