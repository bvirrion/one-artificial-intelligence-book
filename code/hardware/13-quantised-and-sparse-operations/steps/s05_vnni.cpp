// s04 with AVX-VNNI's vpdpbusd, which multiplies unsigned bytes by signed bytes and adds each
// group of four products straight into an int32 lane: no 16-bit intermediate to saturate.
// This core has AVX-VNNI; a processor without it stops at the check in main.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

constexpr int R = 8192, K = 8192;

__attribute__((target("avx2,avxvnni")))
void matvec(const int8_t* w, const uint8_t* x, int32_t* y) {
    for (int r = 0; r < R; r++) {
        __m256i acc = _mm256_setzero_si256();
        for (int k = 0; k < K; k += 32) {
            __m256i xv = _mm256_loadu_si256((const __m256i*)(x + k));
            __m256i wv = _mm256_loadu_si256((const __m256i*)(w + size_t(r) * K + k));
            acc = _mm256_dpbusd_avx_epi32(acc, xv, wv);     // 8 x int32, groups of four
        }
        int32_t lanes[8];
        _mm256_storeu_si256((__m256i*)lanes, acc);
        y[r] = 0;
        for (int32_t v : lanes) y[r] += v;
    }
}

int main() {
    if (!__builtin_cpu_supports("avxvnni")) return std::puts("no AVX-VNNI here"), 0;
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
