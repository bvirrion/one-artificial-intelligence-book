// A matrix-vector product with W of 4,096 x 8,192 in float32, dense with AVX2 fused
// multiply-adds against compressed sparse row (CSR): the nonzero values, their column
// indices, and where each row starts. Random positions, sparsity 50 % to 99 %; the dense
// kernel multiplies the zeros too. The best of five runs each.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

constexpr int R = 4096, K = 8192;

__attribute__((target("avx2,fma")))
void dense(const float* w, const float* x, float* y) {
    for (int r = 0; r < R; r++) {
        const float* wr = w + size_t(r) * K;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        for (int k = 0; k < K; k += 16) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(x + k), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k + 8),
                                 _mm256_loadu_ps(x + k + 8), a1);
        }
        float lanes[8];
        _mm256_storeu_ps(lanes, _mm256_add_ps(a0, a1));
        y[r] = 0;
        for (float v : lanes) y[r] += v;
    }
}

void csr(const float* val, const int32_t* col, const int64_t* start, const float* x,
         float* y) {
    for (int r = 0; r < R; r++) {
        float s = 0;
        for (int64_t i = start[r]; i < start[r + 1]; i++) s += val[i] * x[col[i]];
        y[r] = s;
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
    std::uniform_real_distribution<float> unit(0, 1);
    std::vector<float> w(size_t(R) * K), x(K), y(R), ys(R);
    for (auto& v : x) v = unit(gen);
    for (double sparsity : {0.5, 0.75, 0.9, 0.95, 0.99}) {
        std::vector<float> val;
        std::vector<int32_t> col;
        std::vector<int64_t> start{0};
        for (int r = 0; r < R; r++) {
            for (int k = 0; k < K; k++) {
                float v = unit(gen) < sparsity ? 0.0f : unit(gen);
                w[size_t(r) * K + k] = v;
                if (v != 0) val.push_back(v), col.push_back(k);
            }
            start.push_back(int64_t(val.size()));
        }
        double td = best_ms([&] { dense(w.data(), x.data(), y.data()); });
        double ts = best_ms([&] { csr(val.data(), col.data(), start.data(), x.data(),
                                      ys.data()); });
        float diff = 0;
        for (int r = 0; r < R; r++)
            diff = std::max(diff, std::abs(y[r] - ys[r]) / (1 + y[r]));
        std::printf("sparsity %4.1f%%: dense %5.2f ms, CSR %5.2f ms, CSR / dense %4.2f,"
                    " CSR %5.1f MiB, diff %.0e\n", 100 * sparsity, td, ts, ts / td,
                    val.size() * 8.0 / (1 << 20), diff);
    }
}
