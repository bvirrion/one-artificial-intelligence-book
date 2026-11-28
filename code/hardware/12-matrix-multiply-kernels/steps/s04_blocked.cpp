// s02's best order, ikj, cut into blocks: the loops walk T x T blocks of C, A and B, so a block
// of B is reused for T rows of A while it is still in a cache. Tile sizes 16 to 512, n from the
// command line (1,024 by default); tile 0 is the unblocked ikj loop. The best of three runs.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

void matmul_blocked(int n, int t, const float* a, const float* b, float* c) {
    for (int i0 = 0; i0 < n; i0 += t)
        for (int k0 = 0; k0 < n; k0 += t)
            for (int j0 = 0; j0 < n; j0 += t)                 // one block of C, A and B
                for (int i = i0; i < std::min(i0 + t, n); i++)
                    for (int k = k0; k < std::min(k0 + t, n); k++) {
                        float aik = a[i * n + k];
                        for (int j = j0; j < std::min(j0 + t, n); j++)
                            c[i * n + j] += aik * b[k * n + j];
                    }
}

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 1024;
    std::vector<float> a(n * n), b(n * n), c(n * n);
    for (int i = 0; i < n * n; i++) a[i] = (i + 2 * (i / n)) % 4, b[i] = (3 * i + i / n) % 4;
    for (int t : {0, 16, 32, 64, 128, 256, 512}) {
        double best = 1e30;
        for (int r = 0; r < 3; r++) {
            std::memset(c.data(), 0, sizeof(float) * n * n);
            auto t0 = std::chrono::steady_clock::now();
            matmul_blocked(n, t ? t : n, a.data(), b.data(), c.data());
            std::chrono::duration<double> took = std::chrono::steady_clock::now() - t0;
            best = std::min(best, took.count());
        }
        double check = 0;
        for (float x : c) check += x;
        std::printf("n %d, tile %3d: %6.3f s, %5.2f GFLOP/s, checksum %.0f\n", n, t, best,
                    2.0 * n * n * n / best / 1e9, check);
    }
}
