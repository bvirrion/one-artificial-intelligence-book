// The dot three ways at -O2: one sum, eight sums by hand, and AVX2 with fused multiply-adds.
#include <immintrin.h>

#include <chrono>
#include <cstdio>
#include <vector>

using Ns = std::chrono::duration<double, std::nano>;
template <class T> void keep(const T& value) { asm volatile("" : : "r,m"(value) : "memory"); }

float plain(const float* x, const float* y, int n) {  // one running sum, in order
    float s = 0;
    for (int i = 0; i < n; i++) s += x[i] * y[i];
    return s;
}

float eight(const float* x, const float* y, int n) {  // eight sums: the order is now ours
    float s[8] = {};
    for (int i = 0; i < n; i += 8)
        for (int j = 0; j < 8; j++) s[j] += x[i + j] * y[i + j];
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

__attribute__((target("avx2,fma"))) float avx2(const float* x, const float* y, int n) {
    __m256 acc = _mm256_setzero_ps();  // eight lanes of float
    for (int i = 0; i < n; i += 8)     // n is a multiple of 8
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i), acc);
    float s[8];
    _mm256_storeu_ps(s, acc);
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

int main() {
    std::vector<float> x(4096), y(4096);
    for (int i = 0; i < 4096; i++) x[i] = 0.001f * (i % 97), y[i] = 0.002f * (i % 89);
    using Dot = float (*)(const float*, const float*, int);
    for (auto [name, f] : {std::pair<const char*, Dot>{"plain", plain}, {"eight sums", eight},
                           {"avx2 fma", avx2}}) {
        auto start = std::chrono::steady_clock::now();
        for (int r = 0; r < 100000; r++) keep(x.data()), keep(f(x.data(), y.data(), 4096));
        Ns took = std::chrono::steady_clock::now() - start;
        float last = f(x.data(), y.data(), 4096);
        std::printf("%-10s %7.1f ns a dot, dot %.7f\n", name, took.count() / 1e5, last);
    }
}
