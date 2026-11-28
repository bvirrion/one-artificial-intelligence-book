// Exercise 8: the float sum of s10 with k independent partial sums, added at the end: k additions can be in flight at
// once. Plain -O2, no vectorisation: every addition is one scalar instruction.
#include <chrono>
#include <cstdio>
#include <vector>

template <int K> __attribute__((noipa)) float sum(const float* x, int n) {
    float s[K] = {};
    for (int i = 0; i < n; i += K)
#pragma GCC unroll 16  // unrolled, the K partial sums live in K registers
        for (int k = 0; k < K; k++) s[k] += x[i + k];  // n is a multiple of K here
    float total = 0;
    for (int k = 0; k < K; k++) total += s[k];
    return total;
}

template <int K> void run(const std::vector<float>& x) {
    float r = 0, keep = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < 100000; rep++) keep += r = sum<K>(x.data(), 4096);
    double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / 1e5;
    std::printf("%2d partial sums: %7.1f ns a call, %.3f ns an addition, sum %.7f%s\n", K, ns, ns / 4096, r,
                keep < 0 ? "!" : "");
}

int main() {
    std::vector<float> x(4096);
    for (int i = 0; i < 4096; i++) x[i] = 1.0f / (i + 1);
    run<1>(x);
    run<2>(x);
    run<4>(x);
    run<8>(x);
    run<16>(x);
}
