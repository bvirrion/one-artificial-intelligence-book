// The batch-1 pass split by rows over 1, 2 and 4 threads: does memory or arithmetic bind?
#include <immintrin.h>

#include <chrono>
#include <cstdio>
#include <thread>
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

void threaded(const std::vector<float>& w, const std::vector<float>& x, float* y, int n) {
    std::vector<std::thread> pool;
    for (int t = 0; t < n; t++)  // thread t computes rows [t N / n, (t + 1) N / n)
        pool.emplace_back(matmul<1>, w.data(), x.data(), y, t * N / n, (t + 1) * N / n);
    for (auto& thread : pool) thread.join();
}

int main() {
    std::vector<float> w(size_t(N) * N), x(N), y(N);
    for (size_t i = 0; i < w.size(); i++) w[i] = 0.001f * (i % 101);
    for (int i = 0; i < N; i++) x[i] = 0.01f * (i % 7);
    for (int n : {1, 2, 4}) {
        threaded(w, x, y.data(), n);  // once to warm
        auto start = std::chrono::steady_clock::now();
        for (int r = 0; r < 20; r++) threaded(w, x, y.data(), n);
        double ms = Ns(std::chrono::steady_clock::now() - start).count() / 20 / 1e6;
        std::printf("%d thread%s %5.2f ms a pass, %4.1f GB/s of weights, y[7] %.4f\n", n,
                    n > 1 ? "s:" : ": ", ms, double(N) * N * 4 / (ms * 1e6), y[7]);
    }
}
