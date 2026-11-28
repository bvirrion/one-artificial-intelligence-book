// The textbook triple loop, C = A B for n x n matrices of floats, with the loops in the order
// i, j, k. A and B hold small integers, so every element of C is an exact integer and the
// checksum is the same whatever order the additions take. The best of three runs is timed.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

void matmul_ijk(int n, const float* a, const float* b, float* c) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            float s = 0;
            for (int k = 0; k < n; k++) s += a[i * n + k] * b[k * n + j];  // b down a column
            c[i * n + j] = s;
        }
}

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 512;
    std::vector<float> a(n * n), b(n * n), c(n * n);
    for (int i = 0; i < n * n; i++) a[i] = (i + 2 * (i / n)) % 4, b[i] = (3 * i + i / n) % 4;
    double best = 1e30;
    for (int r = 0; r < 3; r++) {
        auto t0 = std::chrono::steady_clock::now();
        matmul_ijk(n, a.data(), b.data(), c.data());
        std::chrono::duration<double> took = std::chrono::steady_clock::now() - t0;
        best = std::min(best, took.count());
    }
    double check = 0;
    for (float x : c) check += x;
    std::printf("ijk, n %d: %.3f s, %5.2f GFLOP/s, checksum %.0f\n", n, best,
                2.0 * n * n * n / best / 1e9, check);
}
