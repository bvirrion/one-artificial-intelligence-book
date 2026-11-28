#include <cstdio>
#include <cstring>
#ifdef BUGGY
#include "iv_le_bug.hpp"
#else
#include "iv_le.hpp"
#endif

int main() {
  // A header at an odd offset: count 0x12345678 at byte 1, then 1.0f at byte 5.
  unsigned char buf[16] = {0xAA, 0x78, 0x56, 0x34, 0x12, 0x00, 0x00, 0x80, 0x3F};
  unsigned ok = load_le32(buf + 1) == 0x12345678u;
  ok &= load_le_f32(buf + 5) == 1.0f;
#ifndef BUGGY
  unsigned char out[9] = {};
  store_le32(out + 1, 0xDEADBEEFu);
  store_le_f32(out + 5, -2.5f);
  ok &= out[1] == 0xEF && out[4] == 0xDE && load_le_f32(out + 5) == -2.5f;
#endif
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
