// A matrix-vector product y = W x with W of 8,192 x 8,192, in float32 and quantised to int8:
// symmetric scales, one per row of W and one for x, products of int8 added in an int32
// accumulator, and the two scales applied once per output at the end. 256 MiB of float32
// weights against 64 MiB of int8, both larger than the 24 MiB L3. Scalar loops at -O2.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

constexpr int R = 8192, K = 8192;

template <class F> double best_ms(F f) {
    double best = 1e30;
    for (int r = 0; r < 5; r++) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        auto took = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0);
        best = std::min(best, took.count());
    }
    return best;
}

int main() {
    std::mt19937 gen(0);
    std::normal_distribution<float> normal;
    std::vector<float> w(size_t(R) * K), x(K), y(R), yq(R), scale(R);
    for (auto& v : w) v = normal(gen);
    for (auto& v : x) v = normal(gen);
    std::vector<int8_t> wq(size_t(R) * K), xq(K);
    for (int r = 0; r < R; r++) {                      // one symmetric scale per row
        float m = 0;
        for (int k = 0; k < K; k++) m = std::max(m, std::fabs(w[size_t(r) * K + k]));
        scale[r] = m / 127;
        for (int k = 0; k < K; k++)
            wq[size_t(r) * K + k] = int8_t(std::lround(w[size_t(r) * K + k] / scale[r]));
    }
    float mx = 0;
    for (float v : x) mx = std::max(mx, std::fabs(v));
    float sx = mx / 127;
    for (int k = 0; k < K; k++) xq[k] = int8_t(std::lround(x[k] / sx));

    double tf = best_ms([&] {
        for (int r = 0; r < R; r++) {
            float s = 0;
            for (int k = 0; k < K; k++) s += w[size_t(r) * K + k] * x[k];
            y[r] = s;
        }
    });
    double tq = best_ms([&] {
        for (int r = 0; r < R; r++) {
            int32_t acc = 0;                    // a product fits in 16 bits; the sum needs 32
            for (int k = 0; k < K; k++) acc += wq[size_t(r) * K + k] * xq[k];
            yq[r] = float(acc) * scale[r] * sx;        // the scales, once per output
        }
    });
    double err = 0, norm = 0;
    for (int r = 0; r < R; r++) err = std::max(err, double(std::fabs(yq[r] - y[r])));
    for (int r = 0; r < R; r++) norm = std::max(norm, double(std::fabs(y[r])));
    std::printf("float32: %6.1f ms, %4.0f MiB of weights\n", tf, R * K * 4.0 / (1 << 20));
    std::printf("int8:    %6.1f ms, %4.0f MiB of weights, x%.2f\n", tq, R * K * 1.0 / (1 << 20),
                tf / tq);
    std::printf("largest error %.3f against largest output %.1f\n", err, norm);
}
