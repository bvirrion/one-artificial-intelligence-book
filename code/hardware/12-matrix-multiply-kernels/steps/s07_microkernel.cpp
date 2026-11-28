// The GotoBLAS structure around a 6 x 16 micro-kernel. Blocks of B (KC x n) and A (MC x KC) are
// packed into contiguous buffers, padded with zeros to whole panels; the micro-kernel keeps a
// 6 x 16 tile of C in twelve AVX2 registers and updates it with fused multiply-adds, one
// k at a time. Tiles at the edges go through a scratch tile and only their valid part is added.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr int MR = 6, NR = 16, KC = 256, MC = 120;

__attribute__((target("avx2,fma")))
void micro(int kc, const float* ap, const float* bp, float* c, int ldc, int mr, int nr) {
    __m256 acc[MR][2];
#pragma GCC unroll 6
    for (int r = 0; r < MR; r++) acc[r][0] = acc[r][1] = _mm256_setzero_ps();
    for (int p = 0; p < kc; p++) {                     // a rank-1 update of the 6 x 16 tile
        __m256 b0 = _mm256_loadu_ps(bp + p * NR), b1 = _mm256_loadu_ps(bp + p * NR + 8);
#pragma GCC unroll 6
        for (int r = 0; r < MR; r++) {                 // unrolled: acc stays in registers
            __m256 a = _mm256_broadcast_ss(ap + p * MR + r);
            acc[r][0] = _mm256_fmadd_ps(a, b0, acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(a, b1, acc[r][1]);
        }
    }
    float tile[MR][NR];
#pragma GCC unroll 6
    for (int r = 0; r < MR; r++) {
        _mm256_storeu_ps(tile[r], acc[r][0]);
        _mm256_storeu_ps(tile[r] + 8, acc[r][1]);
    }
    for (int r = 0; r < mr; r++)                       // only the valid part of an edge tile
        for (int x = 0; x < nr; x++) c[r * ldc + x] += tile[r][x];
}

void matmul(int n, const float* a, const float* b, float* c) {
    std::vector<float> ap(MC * KC), bp((n + NR) * KC);
    for (int pc = 0; pc < n; pc += KC) {
        int kc = std::min(KC, n - pc);
        for (int j = 0; j < n; j += NR)                // pack B: panels of 16 columns
            for (int p = 0; p < kc; p++)
                for (int x = 0; x < NR; x++)
                    bp[j * kc + p * NR + x] = j + x < n ? b[(pc + p) * n + j + x] : 0.0f;
        for (int ic = 0; ic < n; ic += MC) {
            int mc = std::min(MC, n - ic);
            for (int i = 0; i < mc; i += MR)           // pack A: panels of 6 rows
                for (int p = 0; p < kc; p++)
                    for (int r = 0; r < MR; r++)
                        ap[i * kc + p * MR + r] =
                            i + r < mc ? a[(ic + i + r) * n + pc + p] : 0.0f;
            for (int j = 0; j < n; j += NR)
                for (int i = 0; i < mc; i += MR)
                    micro(kc, &ap[i * kc], &bp[j * kc], &c[(ic + i) * n + j], n,
                          std::min(MR, mc - i), std::min(NR, n - j));
        }
    }
}

int main(int argc, char** argv) {
    for (int i = 1; i < std::max(argc, 2); i++) {
        int n = argc > 1 ? std::atoi(argv[i]) : 1024;
        std::vector<float> a(n * n), b(n * n), c(n * n);
        for (int q = 0; q < n * n; q++)
            a[q] = (q + 2 * (q / n)) % 4, b[q] = (3 * q + q / n) % 4;
        double best = 1e30;
        for (int r = 0; r < 5; r++) {
            std::memset(c.data(), 0, sizeof(float) * n * n);
            auto t0 = std::chrono::steady_clock::now();
            matmul(n, a.data(), b.data(), c.data());
            std::chrono::duration<double> took = std::chrono::steady_clock::now() - t0;
            best = std::min(best, took.count());
        }
        double check = 0;
        for (float x : c) check += x;
        std::printf("micro-kernel, n %d: %.4f s, %6.2f GFLOP/s, checksum %.0f\n", n, best,
                    2.0 * n * n * n / best / 1e9, check);
    }
}
