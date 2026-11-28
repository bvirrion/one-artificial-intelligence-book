#pragma once
#include <condition_variable>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>
#include <vector>

// f on several threads, results handed out in input order; at most `window`
// inputs in progress or waiting to be taken. Destruction stops the workers.
template <class In, class Out>
class OrderedMap {
 public:
  OrderedMap(std::vector<In> in, std::function<Out(const In&)> f, int n, std::size_t w)
      : in_(std::move(in)), f_(std::move(f)), window_(w) {
    for (int i = 0; i < n; ++i)
      pool_.emplace_back([this](std::stop_token st) { work(st); });
  }
  std::optional<Out> next() {  // the result for the next input; nullopt at the end
    std::unique_lock lk(m_);
    if (out_ == in_.size()) return std::nullopt;
    cv_.wait(lk, [&] { return done_.contains(out_); });
    auto node = done_.extract(out_++);
    cv_.notify_all();  // a place in the window is free
    return std::move(node.mapped());
  }
 private:
  void work(std::stop_token st) {
    std::unique_lock lk(m_);
    auto ready = [&] { return taken_ == in_.size() || taken_ < out_ + window_; };
    while (cv_.wait(lk, st, ready)) {  // returns ready(): false on a stop only if idle
      if (taken_ == in_.size()) return;
      auto i = taken_++;
      lk.unlock();
      Out r = f_(in_[i]);  // outside the lock: the workers run in parallel
      lk.lock();
      done_.emplace(i, std::move(r));
      cv_.notify_all();
    }
  }
  std::vector<In> in_;
  std::function<Out(const In&)> f_;
  std::size_t window_, taken_ = 0, out_ = 0;
  std::map<std::size_t, Out> done_;  // finished results, by input index
  std::mutex m_;
  std::condition_variable_any cv_;  // the kind that can wait on a stop_token
  std::vector<std::jthread> pool_;  // last member: stopped and joined first
};
