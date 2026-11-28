#pragma once
#include <bit>
#include <cstdint>

// Little-endian loads and stores at any address, on any host. Shifts work on
// values, so neither the host's byte order nor the alignment of p matters, and
// no pointer is cast to another type (which would break strict aliasing).
inline std::uint32_t load_le32(const unsigned char* p) {
  return std::uint32_t(p[0]) | std::uint32_t(p[1]) << 8 |
         std::uint32_t(p[2]) << 16 | std::uint32_t(p[3]) << 24;
}

inline void store_le32(unsigned char* p, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) p[i] = static_cast<unsigned char>(v >> (8 * i));
}

inline float load_le_f32(const unsigned char* p) {
  return std::bit_cast<float>(load_le32(p));  // the bits, reinterpreted legally
}

inline void store_le_f32(unsigned char* p, float f) {
  store_le32(p, std::bit_cast<std::uint32_t>(f));
}
