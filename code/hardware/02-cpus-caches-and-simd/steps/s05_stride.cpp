// Read one int every `stride` bytes of a 256 MiB buffer, far larger than every cache:
// the time of a pass, and of a touch, against the stride.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

constexpr size_t BYTES = 256u << 20;

double pass_ms(const std::vector<int>& a, size_t step, long& sum) {  // step in ints
    double best = 1e30;
    for (int r = 0; r < 3; r++) {
        auto t0 = std::chrono::steady_clock::now();
        long s = 0;
        for (size_t i = 0; i < a.size(); i += step) s += a[i];
        std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - t0;
        best = std::min(best, took.count());
        sum += s;
    }
    return best;
}

int main() {
    std::vector<int> a(BYTES / sizeof(int), 1);
    long sum = 0;
    for (size_t stride = 4; stride <= 1024; stride *= 2) {
        size_t touches = BYTES / stride;
        double ms = pass_ms(a, stride / sizeof(int), sum);
        std::printf("stride %4zu B: %9zu touches, %6.1f ms a pass, %6.2f ns a touch\n", stride,
                    touches, ms, ms * 1e6 / touches);
    }
    std::printf("checksum %ld\n", sum);
}
