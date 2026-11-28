#pragma once
#include <mutex>
#include <vector>

// The same server with both locks taken by std::scoped_lock, which acquires
// several mutexes without deadlock whatever order other code names them in.
struct ParamServer {
  std::mutex weights_m, grads_m;
  std::vector<float> weights = std::vector<float>(1024);
  std::vector<float> grads = std::vector<float>(1024);

  void apply(float lr) {
    std::scoped_lock both(weights_m, grads_m);
    for (std::size_t i = 0; i < weights.size(); ++i) weights[i] -= lr * grads[i];
  }
  std::vector<float> snapshot_with_grads() {
    std::scoped_lock both(grads_m, weights_m);  // any order: scoped_lock sorts it out
    std::vector<float> out(weights);
    out.insert(out.end(), grads.begin(), grads.end());
    return out;
  }
};
