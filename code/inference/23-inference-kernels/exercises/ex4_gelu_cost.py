"""Exercise 23.4: nanoseconds an element for the exact GELU and its tanh approximation over BASE's 512 hidden values,
at -O2 and with the fast flags. Measured: the best of three runs."""
from common import build, run

SOURCE = r"""
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
int main() {
    std::vector<float> h(512), g(512);
    for (int i = 0; i < 512; i++) h[i] = 0.1f * (i % 61 - 30);
    for (int form = 0; form < 2; form++) {
        double best = 1e30;
        for (int run = 0; run < 3; run++) {
            auto start = std::chrono::steady_clock::now();
            for (int r = 0; r < 20000; r++) {
                for (int i = 0; i < 512; i++) {
                    float u = h[i];
                    g[i] = form ? 0.5f * u * (1.0f + std::tanh(0.7978846f * (u + 0.044715f * u * u * u)))
                                : 0.5f * u * (1.0f + std::erf(u * 0.70710678f));
                }
                asm volatile("" : : "r,m"(g[r % 512]) : "memory");
            }
            std::chrono::duration<double, std::nano> took = std::chrono::steady_clock::now() - start;
            best = std::min(best, took.count() / 20000 / 512);
        }
        std::printf(" %s %.2f ns", form ? "tanh" : "erf", best);
    }
    std::printf("\n");
}
"""
for flags in (["-O2"], ["-O3", "-march=haswell", "-ffast-math"]):
    print(f"{' '.join(flags):30}{run(build(SOURCE, 'ex4', flags))}", end="")
