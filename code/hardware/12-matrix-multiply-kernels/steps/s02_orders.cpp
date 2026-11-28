// The same product with the three loops in each of their six orders. The innermost loop decides
// how memory is walked: along a row of a matrix (contiguous), or down a column (a stride of n
// floats, a new cache line at every step). n = 512, the best of three runs each.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define ORDER(name, X, Y, Z)                                                                \
    {name, [](int n, const float* a, const float* b, float* c) {                         \
         for (int X = 0; X < n; X++)                                                      \
             for (int Y = 0; Y < n; Y++)                                                  \
                 for (int Z = 0; Z < n; Z++) c[i * n + j] += a[i * n + k] * b[k * n + j]; \
     }}

struct Order { const char* name; void (*f)(int, const float*, const float*, float*); };

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 512;
    std::vector<float> a(n * n), b(n * n), c(n * n);
    for (int i = 0; i < n * n; i++) a[i] = (i + 2 * (i / n)) % 4, b[i] = (3 * i + i / n) % 4;
    Order orders[] = {ORDER("ijk", i, j, k), ORDER("ikj", i, k, j), ORDER("jik", j, i, k),
                      ORDER("jki", j, k, i), ORDER("kij", k, i, j), ORDER("kji", k, j, i)};
    for (auto& o : orders) {
        double best = 1e30;
        for (int r = 0; r < 3; r++) {
            std::memset(c.data(), 0, sizeof(float) * n * n);
            auto t0 = std::chrono::steady_clock::now();
            o.f(n, a.data(), b.data(), c.data());
            std::chrono::duration<double> took = std::chrono::steady_clock::now() - t0;
            best = std::min(best, took.count());
        }
        double check = 0;
        for (float x : c) check += x;
        std::printf("%s: %6.3f s, %5.2f GFLOP/s, checksum %.0f\n", o.name, best,
                    2.0 * n * n * n / best / 1e9, check);
    }
}
