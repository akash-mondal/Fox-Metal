#pragma once
// Byte swaps of 16 bytes at a time (big-endian guest data to host order): SSSE3 on x86-64, NEON on
// arm64 (macOS, Android). unit = 4 (32-bit words) or 2 (16-bit halves).

#include <cstdint>

#if   defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define MGSV_SWAP16_TARGET
namespace mgsv::native {
inline void Swap16Bytes(uint8_t* out, const uint8_t* in, uint32_t unit) {
  uint8x16_t v = vld1q_u8(in);
  vst1q_u8(out, unit == 4 ? vrev32q_u8(v) : vrev16q_u8(v));
}
inline void SwapWords(uint8_t* out, const uint8_t* in, uint32_t bytes) {
  for (uint32_t i = 0; i < bytes; i += 16) Swap16Bytes(out + i, in + i, 4);
}
}  // namespace mgsv::native
#else
#define MGSV_SWAP16_TARGET
namespace mgsv::native {
inline void Swap16Bytes(uint8_t* out, const uint8_t* in, uint32_t unit) {
  for (uint32_t i = 0; i < 16; i += unit)
    for (uint32_t b = 0; b < unit; b++) out[i + b] = in[i + unit - 1 - b];
}
inline void SwapWords(uint8_t* out, const uint8_t* in, uint32_t bytes) {
  for (uint32_t i = 0; i < bytes; i += 16) Swap16Bytes(out + i, in + i, 4);
}
}  // namespace mgsv::native
#endif
