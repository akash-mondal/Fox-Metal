// Default locations for native-renderer data and logs: next to the executable.
#pragma once

#include <filesystem>
#include <string>

#include <TargetConditionals.h>
#include <cstdlib>
#include <mach-o/dyld.h>

namespace mgsv::native {

inline std::filesystem::path ExeDir() {
#if   defined(__APPLE__) && TARGET_OS_IPHONE
  // The app bundle is read-only: settings, SPIR-V, caches and logs live in the app's Documents
  // (visible in the Files app and Finder file sharing).
  const char* home = std::getenv("HOME");
  return home ? std::filesystem::path(home) / "Documents" : std::filesystem::current_path();
#else
  char buf[4096];
  uint32_t size = sizeof(buf);
  if (_NSGetExecutablePath(buf, &size) != 0) return std::filesystem::current_path();
  std::error_code ec;
  auto exe = std::filesystem::canonical(buf, ec);
  return ec ? std::filesystem::path(buf).parent_path() : exe.parent_path();
#endif
}

extern bool g_metal;  // metal_shaders.cpp

// SPIR-V of the game's shaders (census output): <exe dir>/spirv. iPhone release: inside the app
// bundle (the player's Mac translated them into the ipa); a Documents/spirv (dev builds) wins.
// iPhone on Metal: spirv_metal, the desktop shaders (constants read through GPU addresses; the
// phones' spirv has them in uniform buffers, which Plume's Metal backend does not bind).
inline std::string DefaultSpirvDir() {
#if defined(__APPLE__) && TARGET_OS_IPHONE
  const char* sub = g_metal ? "spirv_metal" : "spirv";
  std::error_code ec;
  if (!std::filesystem::is_directory(ExeDir() / sub, ec)) {
    char buf[4096];
    uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) == 0) return (std::filesystem::path(buf).parent_path() / sub).string();
  }
  return (ExeDir() / sub).string();
#else
  return (ExeDir() / "spirv").string();
#endif
}

// Dumps and probe output: <exe dir>/logs/<sub>.
inline std::string LogPath(const std::string& sub) { return (ExeDir() / "logs" / sub).string(); }

}  // namespace mgsv::native
