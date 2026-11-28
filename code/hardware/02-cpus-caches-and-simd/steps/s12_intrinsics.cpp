// The saxpy written with AVX2 intrinsics: eight floats a load, one fused multiply-add for
// eight elements. Built with the plain -O2 of every C++ step: the target attribute lets
// this one function use AVX2 and FMA.
#include <immintrin.h>

#include <chrono>
#include <cstdio>
#include <vector>

__attribute__((noipa)) void saxpy(float a, const float* x, float* y, int n) {  // baseline
    for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i];
}

__attribute__((noipa, target("avx2,fma")))
void saxpy_avx2(float a, const float* x, float* y, int n) {
    __m256 va = _mm256_set1_ps(a);  // a in all eight lanes
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i), vy = _mm256_loadu_ps(y + i);  // loadu: any address
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, vx, vy));  // a x + y, one rounding
    }
    for (; i < n; i++) y[i] = a * x[i] + y[i];  // the last n % 8 elements, one at a time
}

template <class F> double ns(F f) {
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 100000; r++) f();
    std::chrono::duration<double, std::nano> took = std::chrono::steady_clock::now() - t0;
    return took.count() / 1e5;
}

int main() {
    std::vector<float> x(4096, 1.0f), y1(4096, 0.0f), y2(4096, 0.0f);
    double plain = ns([&] { saxpy(1e-5f, x.data(), y1.data(), 4096); });
    double avx2 = ns([&] { saxpy_avx2(1e-5f, x.data(), y2.data(), 4096); });
    std::printf("plain loop  %6.1f ns a call, y[0] = %.7f\n", plain, y1[0]);
    std::printf("intrinsics  %6.1f ns a call, y[0] = %.7f\n", avx2, y2[0]);
    std::printf("speedup     %6.1f\n", plain / avx2);
}
