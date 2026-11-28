#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

#include "iv_hot_swap.hpp"

static std::shared_ptr<const Weights> make(int v) {
  auto values = std::vector<float>(4096, float(v));
  return std::make_shared<const Weights>(Weights{v, std::move(values)});
}

int main() {
  WeightsHolder holder(make(0));
  std::atomic<bool> stop{false};
  std::atomic<long> torn{0}, reads{0};
  std::vector<std::thread> readers;
  for (int r = 0; r < 3; ++r)
    readers.emplace_back([&] {
      while (!stop) {
        auto w = holder.get();  // a request's view of the model
        for (float x : w->values) torn += x != float(w->version);
        ++reads;
      }
    });
  for (int v = 1; v <= 300; ++v) holder.swap_in(make(v));
#ifdef BUGGY  // update in place instead of swapping: readers see half-written weights
  auto live = std::const_pointer_cast<Weights>(holder.get());
  for (int v = 301; v <= 400; ++v)
    for (auto& x : live->values) x = float(v);
#endif
  stop = true;
  for (auto& t : readers) t.join();
  std::printf("%s torn=%ld\n", torn ? "FAIL" : "ok", torn.load());
  return torn ? 1 : 0;
}
