// One decode step's attention scores over a 4,096-token cache, with the keys in two layouts.
#include <chrono>
#include <cstdio>
#include <vector>

constexpr int H = 32, D = 128, T = 4096;  // heads, head width, cached tokens: 64 MiB of keys
using Ns = std::chrono::duration<double, std::nano>;

float dot(const float* x, const float* y) {
    float s = 0;
    for (int i = 0; i < D; i++) s += x[i] * y[i];
    return s;
}

// token-major: key[t][h][i], the order a cache grows in, one token at a time
float token_major(const std::vector<float>& k, const std::vector<float>& q, float* s) {
    for (int h = 0; h < H; h++)
        for (size_t t = 0; t < T; t++) s[h * T + t] = dot(&q[h * D], &k[(t * H + h) * D]);
    return s[H * T - 1];
}

// head-major: key[h][t][i], each head's keys side by side
float head_major(const std::vector<float>& k, const std::vector<float>& q, float* s) {
    for (int h = 0; h < H; h++)
        for (size_t t = 0; t < T; t++) s[h * T + t] = dot(&q[h * D], &k[(h * T + t) * D]);
    return s[H * T - 1];
}

int main() {
    std::vector<float> k(size_t(H) * T * D), q(H * D), s(H * T);
    for (size_t i = 0; i < k.size(); i++) k[i] = 0.001f * (i % 101);
    for (int i = 0; i < H * D; i++) q[i] = 0.01f * (i % 7);
    using Scores = float (*)(const std::vector<float>&, const std::vector<float>&, float*);
    for (auto [name, f] : {std::pair<const char*, Scores>{"token-major", token_major},
                           {"head-major", head_major}}) {
        f(k, q, s.data());  // once to warm
        auto start = std::chrono::steady_clock::now();
        for (int r = 0; r < 20; r++) f(k, q, s.data());
        Ns took = std::chrono::steady_clock::now() - start;
        double step = took.count() / 20;  // ns
        std::printf("%-11s %6.2f ms a step, %.2f GB/s of keys\n", name, step / 1e6,
                    double(k.size()) * 4 / step);
    }
}
