// 2:4 sparsity on the CPU: W of 8,192 x 8,192 float32 pruned to the two largest of every four
// weights, stored as the two values and their two positions, 2 bits each, packed four bits a
// group. The same product, dense with AVX2 fused multiply-adds on the pruned matrix (zeros
// included) and sparse with a scalar loop that reads x at the two stored positions.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

constexpr int R = 8192, K = 8192, G = K / 4;           // G groups of four per row

__attribute__((target("avx2,fma")))
void dense(const float* w, const float* x, float* y) {
    for (int r = 0; r < R; r++) {
        const float* wr = w + size_t(r) * K;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        for (int k = 0; k < K; k += 16) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(x + k), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k + 8), _mm256_loadu_ps(x + k + 8), a1);
        }
        float lanes[8];
        _mm256_storeu_ps(lanes, _mm256_add_ps(a0, a1));
        y[r] = 0;
        for (float v : lanes) y[r] += v;
    }
}

void sparse(const float* val, const uint8_t* pos, const float* x, float* y) {
    for (int r = 0; r < R; r++) {
        float s0 = 0, s1 = 0;
        for (int g = 0; g < G; g++) {
            size_t i = size_t(r) * G + g;
            uint8_t p = pos[i / 2] >> (4 * (i % 2));   // this group's four bits
            s0 += val[2 * i] * x[4 * g + (p & 3)];
            s1 += val[2 * i + 1] * x[4 * g + (p >> 2 & 3)];
        }
        y[r] = s0 + s1;
    }
}

template <class F> double best_ms(F f) {
    double best = 1e30;
    for (int rep = 0; rep < 5; rep++) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        best = std::min(best, std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

int main() {
    std::mt19937 gen(0);
    std::normal_distribution<float> normal;
    std::vector<float> w(size_t(R) * K), val(size_t(R) * K / 2), x(K), y(R), ys(R);
    std::vector<uint8_t> pos(size_t(R) * G / 2);
    for (auto& v : x) v = normal(gen);
    for (size_t i = 0; i < size_t(R) * G; i++) {       // keep the two largest of each four
        float* q = &w[4 * i];
        for (int j = 0; j < 4; j++) q[j] = normal(gen);
        int a = 0, b = 1;
        if (std::fabs(q[b]) > std::fabs(q[a])) std::swap(a, b);
        for (int j = 2; j < 4; j++)
            if (std::fabs(q[j]) > std::fabs(q[a])) b = a, a = j;
            else if (std::fabs(q[j]) > std::fabs(q[b])) b = j;
        if (a > b) std::swap(a, b);
        val[2 * i] = q[a], val[2 * i + 1] = q[b];
        for (int j = 0; j < 4; j++)
            if (j != a && j != b) q[j] = 0;
        pos[i / 2] |= uint8_t((a | b << 2) << (4 * (i % 2)));
    }
    double td = best_ms([&] { dense(w.data(), x.data(), y.data()); });
    double ts = best_ms([&] { sparse(val.data(), pos.data(), x.data(), ys.data()); });
    float diff = 0;
    for (int r = 0; r < R; r++) diff = std::max(diff, std::fabs(y[r] - ys[r]));
    std::printf("dense on the pruned matrix: %6.2f ms, %5.1f MiB\n", td,
                R * K * 4.0 / (1 << 20));
    std::printf("2:4 values and positions:   %6.2f ms, %5.1f MiB, sparse / dense %.2f\n", ts,
                (val.size() * 4.0 + pos.size()) / (1 << 20), ts / td);
    std::printf("largest difference %.1e\n", diff);
}
