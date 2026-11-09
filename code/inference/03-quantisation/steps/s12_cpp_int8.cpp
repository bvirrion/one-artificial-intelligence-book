// A 512 x 128 matrix times a vector, three ways: float32, int8 with an int32 accumulator, int8 with an int16 one.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

constexpr int ROWS = 512, COLS = 128, REPEATS = 20000;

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
    std::vector<float> wf(ROWS * COLS), xf(COLS), yf(ROWS);
    std::vector<int8_t> wq(ROWS * COLS), xq(COLS);
    std::vector<int32_t> y32(ROWS);
    std::vector<int16_t> y16(ROWS);
    uint32_t state = 1;
    auto next = [&] { state = state * 1664525u + 1013904223u; return int(state >> 24) - 128; };  // -128..127
    auto int8 = [&] { int v = next(); return int8_t(v < -127 ? -127 : v); };  // -127..127, as symmetric int8
    for (auto& w : wq) w = int8();
    for (auto& x : xq) x = int8();
    for (int i = 0; i < ROWS * COLS; ++i) wf[i] = wq[i] * 0.01f;
    for (int j = 0; j < COLS; ++j) xf[j] = xq[j] * 0.02f;

    volatile float sink = 0;
    double tf = best_us([&] {
        for (int i = 0; i < ROWS; ++i) {
            float s = 0;
            for (int j = 0; j < COLS; ++j) s += wf[i * COLS + j] * xf[j];
            yf[i] = s;
        }
        sink = yf[0];
    });
    double tq = best_us([&] {
        for (int i = 0; i < ROWS; ++i) {
            int32_t s = 0;
            for (int j = 0; j < COLS; ++j) s += int32_t(wq[i * COLS + j]) * xq[j];
            y32[i] = s;
        }
        sink = float(y32[0]);
    });
    std::printf("float32 %.2f us, int8 with int32 sum %.2f us: ratio %.2f\n", tf, tq, tf / tq);
    std::printf("bytes of weights: float32 %zu, int8 %zu\n", wf.size() * 4, wq.size());

    for (int i = 0; i < ROWS; ++i) {  // the same sums in an accumulator of 16 bits
        int16_t s = 0;
        for (int j = 0; j < COLS; ++j) s += int32_t(wq[i * COLS + j]) * xq[j];
        y16[i] = s;
    }
    int wrong = 0, largest = 0;
    for (int i = 0; i < ROWS; ++i) {
        wrong += y16[i] != y32[i];
        largest = std::max(largest, y32[i] < 0 ? -y32[i] : y32[i]);
    }
    std::printf("row 0: int32 sum %d, int16 sum %d\n", y32[0], y16[0]);
    std::printf("int16 sums wrong in %d of %d rows; largest |sum| %d\n", wrong, ROWS, largest);
}
