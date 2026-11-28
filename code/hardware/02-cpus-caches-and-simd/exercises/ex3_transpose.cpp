// Exercise 3: transpose a 4,096 by 4,096 float matrix naively and in square tiles of 8, 16 and 32; time each, and
// check that every version gives the same matrix.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

constexpr int N = 4096;

void naive(const std::vector<float>& a, std::vector<float>& t) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) t[size_t(j) * N + i] = a[size_t(i) * N + j];
}

void tiled(const std::vector<float>& a, std::vector<float>& t, int B) {
    for (int ii = 0; ii < N; ii += B)
        for (int jj = 0; jj < N; jj += B)
            for (int i = ii; i < ii + B; i++)
                for (int j = jj; j < jj + B; j++) t[size_t(j) * N + i] = a[size_t(i) * N + j];
}

template <class F> double best_ms(F f) {
    double best = 1e30;
    for (int r = 0; r < 3; r++) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

int main() {
    std::vector<float> a(size_t(N) * N), t1(a.size()), t2(a.size());
    for (size_t k = 0; k < a.size(); k++) a[k] = float(k % 1000);
    double n = best_ms([&] { naive(a, t1); });
    std::printf("naive        %6.1f ms\n", n);
    for (int B : {8, 16, 32}) {
        double t = best_ms([&] { tiled(a, t2, B); });
        std::printf("tiles of %2d  %6.1f ms, naive / tiled %4.1f, same result: %s\n", B, t, n / t,
                    t1 == t2 ? "yes" : "no");
    }
}
