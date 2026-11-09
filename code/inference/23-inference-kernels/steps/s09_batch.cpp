// A 4,096 x 4,096 weight times one vector, then times a batch of vectors in one pass.
#include <immintrin.h>

#include <chrono>
#include <cstdio>
#include <vector>

constexpr int N = 4096;  // 64 MiB of float weights: far more than any cache
using Ns = std::chrono::duration<double, std::nano>;

// y[b][r] = W[r] . x[b] for every row r and every vector b of the batch; W is read once
template <int B>
__attribute__((target("avx2,fma"))) void matmul(const float* w, const float* x, float* y,
                                                int r0, int r1) {
    for (int r = r0; r < r1; r++) {
        __m256 acc[B];
        for (int b = 0; b < B; b++) acc[b] = _mm256_setzero_ps();
        for (int i = 0; i < N; i += 8) {
            __m256 wi = _mm256_loadu_ps(w + size_t(r) * N + i);  // one load of the weights
            for (int b = 0; b < B; b++)                           // serves the whole batch
                acc[b] = _mm256_fmadd_ps(wi, _mm256_loadu_ps(x + b * N + i), acc[b]);
        }
        for (int b = 0; b < B; b++) {
            float s[8];
            _mm256_storeu_ps(s, acc[b]);
            y[b * N + r] = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
        }
    }
}

template <int B> void bench(const std::vector<float>& w, const std::vector<float>& x) {
    std::vector<float> y(B * N);
    matmul<B>(w.data(), x.data(), y.data(), 0, N);  // once to warm
    auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < 10; r++) matmul<B>(w.data(), x.data(), y.data(), 0, N);
    double ms = Ns(std::chrono::steady_clock::now() - start).count() / 10 / 1e6;
    std::printf("batch %2d: %6.2f ms a pass, %5.2f ms a vector, %4.1f GB/s of weights\n", B,
                ms, ms / B, double(N) * N * 4 / (ms * 1e6));
}

int main() {
    std::vector<float> w(size_t(N) * N), x(16 * N);
    for (size_t i = 0; i < w.size(); i++) w[i] = 0.001f * (i % 101);
    for (size_t i = 0; i < x.size(); i++) x[i] = 0.01f * (i % 7);
    bench<1>(w, x), bench<2>(w, x), bench<4>(w, x), bench<8>(w, x), bench<16>(w, x);
}
