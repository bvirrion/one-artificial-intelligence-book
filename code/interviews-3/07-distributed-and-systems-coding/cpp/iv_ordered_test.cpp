#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>

#include "iv_ordered.hpp"

// A stand-in tokenizer: the token count of a document, after a variable delay.
static std::atomic<long> consumed{0}, peak{0};

static long tokenize(const std::string& doc) {
  long i = std::stol(doc.substr(4));  // "doc 17" -> 17
  long lead = i - consumed.load();  // how far ahead of the consumer this input is
  long p = peak.load();
  while (lead > p && !peak.compare_exchange_weak(p, lead)) {}
  std::this_thread::sleep_for(std::chrono::microseconds((i * 7919) % 300));
  return 3 * i + 1;
}

int main() {
  constexpr long n = 2000, window = 16;
  std::vector<std::string> docs;
  for (long i = 0; i < n; ++i) docs.push_back("doc " + std::to_string(i));
  long wrong = 0;
  {
    OrderedMap<std::string, long> m(docs, tokenize, 4, window);
    for (long i = 0; i < n; ++i) {
      auto r = m.next();
      wrong += !r || *r != 3 * i + 1;  // in order, every one
      if (i % 4 == 0) std::this_thread::sleep_for(std::chrono::microseconds(300));
      ++consumed;
    }
    wrong += m.next().has_value();
  }
  {
    OrderedMap<std::string, long> early(docs, tokenize, 4, window);
    for (int i = 0; i < 10; ++i) early.next();
  }  // destroyed with work left: the workers must stop, not hang
  bool ok = wrong == 0 && peak <= window;
  std::printf("%s wrong=%ld in_window=%d\n", ok ? "ok" : "FAIL", wrong, peak <= window);
  return ok ? 0 : 1;
}
