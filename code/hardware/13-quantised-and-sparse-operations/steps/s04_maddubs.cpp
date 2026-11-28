// The int8 product with AVX2: vpmaddubsw multiplies 32 unsigned bytes of x by 32 signed
// bytes of W and adds adjacent pairs into 16-bit sums, saturating; vpmaddwd adds pairs of
// those into 8 int32 sums. Activations are unsigned (after a ReLU, or shifted by 128).
// Run on activations up to 127 and up to 255, against the exact int32 sums, and timed.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

constexpr int R = 8192, K = 8192;

__attribute__((target("avx2")))
void matvec(const int8_t* w, const uint8_t* x, int32_t* y) {
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = 0; r < R; r++) {
        __m256i acc = _mm256_setzero_si256();
        for (int k = 0; k < K; k += 32) {
            __m256i xv = _mm256_loadu_si256((const __m256i*)(x + k));
            __m256i wv = _mm256_loadu_si256((const __m256i*)(w + size_t(r) * K + k));
            __m256i pairs = _mm256_maddubs_epi16(xv, wv);     // 16 x int16, saturating
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones));
        }
        int32_t lanes[8];
        _mm256_storeu_si256((__m256i*)lanes, acc);
        y[r] = 0;
        for (int32_t v : lanes) y[r] += v;
    }
}

int main() {
    std::mt19937 gen(0);
    std::uniform_int_distribution<int> weight(-127, 127);
    std::vector<int8_t> w(size_t(R) * K);
    for (auto& v : w) v = int8_t(weight(gen));
    std::vector<int32_t> y(R), exact(R);
    for (int top : {127, 255}) {
        std::uniform_int_distribution<int> act(0, top);
        std::vector<uint8_t> x(K);
        for (auto& v : x) v = uint8_t(act(gen));
        for (int r = 0; r < R; r++) {
            int64_t s = 0;
            for (int k = 0; k < K; k++) s += int32_t(w[size_t(r) * K + k]) * x[k];
            exact[r] = int32_t(s);
        }
        double best = 1e30;
        for (int rep = 0; rep < 5; rep++) {
            auto t0 = std::chrono::steady_clock::now();
            matvec(w.data(), x.data(), y.data());
            auto ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0);
            best = std::min(best, ms.count());
        }
        int wrong = 0;
        for (int r = 0; r < R; r++) wrong += y[r] != exact[r];
        std::printf("x up to %3d: %5.1f ms, %4d of %d rows wrong\n", top, best, wrong, R);
    }
}
