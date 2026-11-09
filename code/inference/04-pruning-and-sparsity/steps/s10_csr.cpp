// A 512 x 128 matrix times a vector: dense, and in compressed sparse row form, at several shares of zeros.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

constexpr int ROWS = 512, COLS = 128, REPEATS = 20000;

struct CSR {  // the non-zeros row by row: values, their columns, and where each row starts
    std::vector<float> values;
    std::vector<int32_t> columns;
    std::vector<int32_t> row_start;  // ROWS + 1 entries; row i is values[row_start[i] .. row_start[i + 1])
};

CSR to_csr(const std::vector<float>& dense) {
    CSR m;
    m.row_start.push_back(0);
    for (int i = 0; i < ROWS; ++i) {
        for (int j = 0; j < COLS; ++j)
            if (dense[i * COLS + j] != 0.0f) {
                m.values.push_back(dense[i * COLS + j]);
                m.columns.push_back(j);
            }
        m.row_start.push_back(int32_t(m.values.size()));
    }
    return m;
}

template <class F> double best_us(F f) {  // best of five runs of REPEATS calls, microseconds per call
    double best = 1e30;
    for (int run = 0; run < 5; ++run) {
        auto start = std::chrono::steady_clock::now();
        for (int r = 0; r < REPEATS; ++r) f();
        std::chrono::duration<double, std::micro> took = std::chrono::steady_clock::now() - start;
        best = std::min(best, took.count() / REPEATS);
    }
    return best;
}

int main() {
    std::vector<float> w(ROWS * COLS), x(COLS), y(ROWS);
    uint32_t state = 1;
    auto next = [&] { state = state * 1664525u + 1013904223u; return (state >> 8) / 16777216.0f; };  // [0, 1)
    for (auto& v : x) v = next() - 0.5f;
    volatile float sink = 0;
    std::printf("zeros  dense us  csr us  csr/dense  csr bytes (dense %d)\n", ROWS * COLS * 4);
    for (double zeros : {0.0, 0.5, 0.7, 0.9, 0.95, 0.99}) {
        for (auto& v : w) v = next() < zeros ? 0.0f : next() - 0.5f;
        CSR m = to_csr(w);
        double dense = best_us([&] {
            for (int i = 0; i < ROWS; ++i) {
                float s = 0;
                for (int j = 0; j < COLS; ++j) s += w[i * COLS + j] * x[j];
                y[i] = s;
            }
            sink = y[0];
        });
        double sparse = best_us([&] {
            for (int i = 0; i < ROWS; ++i) {
                float s = 0;
                for (int k = m.row_start[i]; k < m.row_start[i + 1]; ++k) s += m.values[k] * x[m.columns[k]];
                y[i] = s;
            }
            sink = y[0];
        });
        size_t bytes = m.values.size() * 8 + m.row_start.size() * 4;
        std::printf("%4.0f%%  %8.2f  %6.2f  %9.2f  %zu\n", 100 * zeros, dense, sparse, sparse / dense, bytes);
    }
}
