#include <cstdio>
#include <thread>

#include "iv_slot_ring.hpp"

struct Batch {
  long seq;
  int tokens[256];
};

int main() {
  static SlotRing<Batch, 8> ring;
  constexpr long n = 100000;
  long bad = 0;
  std::thread consumer([&] {
    for (long want = 0; want < n;) {
      const Batch* b = ring.peek();
      if (!b) { std::this_thread::yield(); continue; }
      for (int i = 0; i < 256; ++i) bad += b->tokens[i] != int((b->seq + i) % 50000);
      bad += b->seq != want++;
      ring.release();
    }
  });
  for (long s = 0; s < n;) {
    Batch* b = ring.claim();
    if (!b) { std::this_thread::yield(); continue; }
    b->seq = s;
    for (int i = 0; i < 256; ++i) b->tokens[i] = int((s + i) % 50000);
    ring.commit();
    ++s;
  }
  consumer.join();
  std::printf("%s %ld\n", bad ? "FAIL" : "ok", bad);
  return bad ? 1 : 0;
}
