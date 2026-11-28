// One dot product of 8,192 int8 pairs added in an int16 accumulator and in an int32 one, on
// small values (|v| <= 3) and on the full int8 range. The int16 sum wraps around silently.
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    std::mt19937 gen(0);
    for (int top : {3, 127}) {
        std::uniform_int_distribution<int> pick(-top, top);
        std::vector<int8_t> a(8192), b(8192);
        for (int k = 0; k < 8192; k++) a[k] = int8_t(pick(gen)), b[k] = int8_t(pick(gen));
        int16_t acc16 = 0;
        int32_t acc32 = 0, first = -1;
        for (int k = 0; k < 8192; k++) {
            int32_t p = a[k] * b[k];
            acc16 = int16_t(acc16 + p);                // wraps modulo 65,536
            acc32 += p;
            if (first < 0 && acc16 != acc32) first = k;
        }
        std::printf("|v| <= %3d: int16 sum %7d, int32 sum %7d", top, acc16, acc32);
        if (first < 0) std::printf(", never wrong\n");
        else std::printf(", first wrong after %d products\n", first + 1);
    }
}
