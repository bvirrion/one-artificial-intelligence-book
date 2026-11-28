// s07 without its edge cases: the micro-kernel is called only for whole 6 x 16 tiles, as if
// every size were a multiple of 6 and of 16. Tried on 960 = 6 x 160 = 16 x 60, on 1,000 and
// on 1,024; with these A and B the right checksum is 9 n^3 / 4 when 4 divides n.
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
            for (int j = 0; j + NR <= n; j += NR)      // whole tiles only
                for (int i = 0; i + MR <= mc; i += MR)
                    micro(kc, &ap[i * kc], &bp[j * kc], &c[(ic + i) * n + j], n, MR, NR);
        }
    }
}

int main() {
    for (int n : {960, 1000, 1024}) {
        std::vector<float> a(n * n), b(n * n), c(n * n);
        for (int q = 0; q < n * n; q++)
            a[q] = (q + 2 * (q / n)) % 4, b[q] = (3 * q + q / n) % 4;
        matmul(n, a.data(), b.data(), c.data());
        double check = 0;
        for (float x : c) check += x;
        std::printf("n %4d: checksum %.0f, right %.0f, %s\n", n, check, 9.0 * n * n * n / 4,
                    check == 9.0 * n * n * n / 4 ? "equal" : "WRONG");
    }
}
