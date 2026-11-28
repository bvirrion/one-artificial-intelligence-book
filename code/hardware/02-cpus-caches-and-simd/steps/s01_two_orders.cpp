// Sum a 4,096 by 4,096 matrix of floats row by row, then column by column:
// the same additions in two orders.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

constexpr int N = 4096;

double sum_rows(const std::vector<float>& a) {  // a[i][j] is a[i * N + j]: a row is contiguous
    double s = 0;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) s += a[i * N + j];
    return s;
}

double sum_cols(const std::vector<float>& a) {  // the same elements, one column at a time
    double s = 0;
    for (int j = 0; j < N; j++)
        for (int i = 0; i < N; i++) s += a[i * N + j];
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
    std::vector<float> a(size_t(N) * N);
    for (size_t k = 0; k < a.size(); k++) a[k] = float(k % 7);  // small integers: exact sums
    double rows, cols;
    double t_rows = best_ms([&] { return sum_rows(a); }, rows);
    double t_cols = best_ms([&] { return sum_cols(a); }, cols);
    std::printf("row order    %8.1f ms, sum %.0f\n", t_rows, rows);
    std::printf("column order %8.1f ms, sum %.0f\n", t_cols, cols);
    std::printf("column / row %8.1f\n", t_cols / t_rows);
}
