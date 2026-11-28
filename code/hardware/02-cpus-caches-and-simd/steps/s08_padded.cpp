// Sum a 4,096 by 4,096 matrix of floats by columns, with rows 4,096 floats apart and then
// 4,112: the padding that s07's simulator says removes the conflict misses.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

constexpr int N = 4096;

double sum_cols(const std::vector<float>& a, int pitch) {  // a[i][j] is a[i * pitch + j]
    double s = 0;
    for (int j = 0; j < N; j++)
        for (int i = 0; i < N; i++) s += a[size_t(i) * pitch + j];
    return s;
}

template <class F> double best_ms(F f, double& result) {  // the fastest of five runs, in ms
    double best = 1e30;
    for (int r = 0; r < 5; r++) {
        auto t0 = std::chrono::steady_clock::now();
        result = f();
        std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - t0;
        best = std::min(best, took.count());
    }
    return best;
}

int main() {
    double first = 0;
    for (int pitch : {N, N + 16}) {  // 16 floats: one cache line of padding a row
        std::vector<float> a(size_t(N) * pitch, 0.0f);
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++) a[size_t(i) * pitch + j] = float((i * N + j) % 7);
        double cols;
        double t_cols = best_ms([&] { return sum_cols(a, pitch); }, cols);
        if (first == 0) first = t_cols;
        std::printf("pitch %d: columns %6.1f ms, sum %.0f, %.2f of the first\n", pitch, t_cols,
                    cols, t_cols / first);
    }
}
