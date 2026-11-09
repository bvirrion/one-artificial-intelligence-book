"""Exercise 23.7: one decode step's scores with the keys head-major, key[h][t][i], against transposed, key[h][i][t],
both at -O3 -march=haswell with no fast-math. Transposed, the loop over tokens adds into independent sums. Measured:
the best of five steps; the scores are compared too."""
from common import build, run

SOURCE = r"""
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
constexpr int H = 32, D = 128, T = 4096;
int main() {
    std::vector<float> k(size_t(H) * T * D), kt(k.size()), q(H * D), s(H * T), st(H * T);
    for (size_t h = 0; h < H; h++)
        for (size_t t = 0; t < T; t++)
            for (size_t i = 0; i < D; i++)
                k[(h * T + t) * D + i] = kt[(h * D + i) * T + t] = 0.001f * (((h * T + t) * D + i) % 101);
    for (int i = 0; i < H * D; i++) q[i] = 0.01f * (i % 7);
    double best[2] = {1e30, 1e30};
    for (int run = 0; run < 5; run++) {
        auto start = std::chrono::steady_clock::now();
        for (size_t h = 0; h < H; h++)  // head-major: one dot of 128 for each token
            for (size_t t = 0; t < T; t++) {
                float acc = 0;
                for (size_t i = 0; i < D; i++) acc += q[h * D + i] * k[(h * T + t) * D + i];
                s[h * T + t] = acc;
            }
        auto mid = std::chrono::steady_clock::now();
        for (size_t h = 0; h < H; h++) {  // transposed: 4,096 running sums, one for each token
            float* out = &st[h * T];
            for (size_t t = 0; t < T; t++) out[t] = 0;
            for (size_t i = 0; i < D; i++)
                for (size_t t = 0; t < T; t++) out[t] += q[h * D + i] * kt[(h * D + i) * T + t];
        }
        auto end = std::chrono::steady_clock::now();
        best[0] = std::min(best[0], std::chrono::duration<double, std::milli>(mid - start).count());
        best[1] = std::min(best[1], std::chrono::duration<double, std::milli>(end - mid).count());
    }
    float diff = 0;
    for (int i = 0; i < H * T; i++) diff = std::max(diff, std::abs(s[i] - st[i]));
    std::printf("head-major %.2f ms, transposed %.2f ms; largest difference in a score %.1e\n", best[0], best[1],
                diff);
}
"""
print(run(build(SOURCE, "ex7", ["-O3", "-march=haswell"])), end="")
