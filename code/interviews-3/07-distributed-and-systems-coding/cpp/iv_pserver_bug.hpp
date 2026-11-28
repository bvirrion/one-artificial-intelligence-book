#pragma once
#include <mutex>
#include <vector>

// A parameter server's two operations, each called from many threads.
struct ParamServer {
  std::mutex weights_m, grads_m;
  std::vector<float> weights = std::vector<float>(1024);
  std::vector<float> grads = std::vector<float>(1024);

  void apply(float lr) {  // called by the optimiser thread
    std::lock_guard w(weights_m);
    std::lock_guard g(grads_m);
    for (std::size_t i = 0; i < weights.size(); ++i) weights[i] -= lr * grads[i];
  }
  std::vector<float> snapshot_with_grads() {  // called by the checkpoint thread
    std::lock_guard g(grads_m);
    std::lock_guard w(weights_m);
    std::vector<float> out(weights);
    out.insert(out.end(), grads.begin(), grads.end());
    return out;
  }
};
