#pragma once
#include <memory>
#include <mutex>
#include <vector>

struct Weights {
  int version;
  std::vector<float> values;
};

// A model server swaps in new weights while requests are running. A request
// copies the shared_ptr under a short lock and then reads without any lock:
// its weights stay alive and unchanged until it drops them, however many
// swaps happen meanwhile. The last owner frees the old weights.
class WeightsHolder {
 public:
  explicit WeightsHolder(std::shared_ptr<const Weights> w) : cur_(std::move(w)) {}
  std::shared_ptr<const Weights> get() const {
    std::lock_guard lk(m_);
    return cur_;
  }
  void swap_in(std::shared_ptr<const Weights> next) {
    {
      std::lock_guard lk(m_);
      cur_.swap(next);
    }  // `next` now holds the old weights, released here, outside the lock
  }

 private:
  mutable std::mutex m_;
  std::shared_ptr<const Weights> cur_;
};
