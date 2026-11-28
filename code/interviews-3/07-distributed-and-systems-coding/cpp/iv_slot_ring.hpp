#pragma once
#include <atomic>
#include <cstddef>

// One loader thread fills batches in place, one training thread reads them in
// place: claim() a free slot, fill it, commit(); peek() the oldest, use it,
// release(). N is a power of two; the indices only grow (wrap-around is fine).
template <class T, std::size_t N>
class SlotRing {
  static_assert((N & (N - 1)) == 0, "N must be a power of two");

 public:
  T* claim() {  // producer only; nullptr when every slot is in use
    auto h = head_.load(std::memory_order_relaxed);
    if (h - tail_.load(std::memory_order_acquire) == N) return nullptr;
    return &slots_[h & (N - 1)];  // acquire: the consumer is done with it
  }
  void commit() {  // release: the slot's contents before the new head
    head_.store(head_.load(std::memory_order_relaxed) + 1, std::memory_order_release);
  }
  const T* peek() {  // consumer only; nullptr when nothing is committed
    auto t = tail_.load(std::memory_order_relaxed);
    if (head_.load(std::memory_order_acquire) == t) return nullptr;
    return &slots_[t & (N - 1)];
  }
  void release() {  // release: our reads of the slot happen before its reuse
    tail_.store(tail_.load(std::memory_order_relaxed) + 1, std::memory_order_release);
  }

 private:
  alignas(64) std::atomic<std::size_t> head_{0};  // written by the producer
  alignas(64) std::atomic<std::size_t> tail_{0};  // written by the consumer
  alignas(64) T slots_[N];
};
