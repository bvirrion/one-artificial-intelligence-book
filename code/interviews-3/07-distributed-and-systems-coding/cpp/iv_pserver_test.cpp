#include <cstdio>
#include <thread>
#ifdef BUGGY
#include "iv_pserver_bug.hpp"
#else
#include "iv_pserver.hpp"
#endif

int main() {
  ParamServer ps;
  for (auto& g : ps.grads) g = 1.0f;
  // One thread first, so that each lock order is seen even if the threads never
  // collide: ThreadSanitizer reports an inversion from that alone.
  ps.apply(0.5f);
  ps.snapshot_with_grads();
#ifndef BUGGY  // the buggy server can deadlock for real here
  std::thread a([&] { for (int i = 0; i < 200; ++i) ps.apply(0.001f); });
  std::thread b([&] { for (int i = 0; i < 200; ++i) ps.snapshot_with_grads(); });
  a.join();
  b.join();
#endif
  bool ok = ps.snapshot_with_grads().size() == 2048;
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
