#pragma once
#include <cstdint>

// Reads a u32 and a float from a byte buffer, as found in a tensor file reader.
inline std::uint32_t load_le32(const unsigned char* p) {
  return *reinterpret_cast<const std::uint32_t*>(p);
}

inline float load_le_f32(const unsigned char* p) {
  return *reinterpret_cast<const float*>(p);
}
