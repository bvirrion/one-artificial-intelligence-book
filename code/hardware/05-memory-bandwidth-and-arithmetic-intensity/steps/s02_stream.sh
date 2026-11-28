# STREAM's four kernels on one core, over arrays of 32 Mi doubles (256 MiB each, ten times
# this laptop's 24 MiB L3): copy, scale, add, triad, each the fastest of ten runs. Compiled
# like chapter 2's fast saxpy, vectorised for AVX2: the benchmark must not be the bottleneck.
set -e
DIR=$(mktemp -d)
cat > "$DIR/stream.cpp" <<'CPP'
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

constexpr size_t N = size_t(1) << 25;
std::vector<double> a(N, 1.0), b(N, 2.0), c(N, 0.0);

template <class F> double best_s(F f) {  // the fastest of ten runs, in seconds
    double best = 1e30;
    for (int r = 0; r < 10; r++) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        std::chrono::duration<double> took = std::chrono::steady_clock::now() - t0;
        best = std::min(best, took.count());
    }
    return best;
}

void report(const char* name, int bytes_per_element, double s) {  // STREAM's byte count
    std::printf("%-6s %2d bytes an element  %6.1f ms  %5.1f GB/s\n", name, bytes_per_element,
                s * 1e3, bytes_per_element * double(N) / s / 1e9);
}

int main() {
    const double q = 3.0;
    report("copy", 16, best_s([&] { for (size_t i = 0; i < N; i++) c[i] = a[i]; }));
    report("scale", 16, best_s([&] { for (size_t i = 0; i < N; i++) b[i] = q * c[i]; }));
    report("add", 24, best_s([&] { for (size_t i = 0; i < N; i++) c[i] = a[i] + b[i]; }));
    report("triad", 24, best_s([&] { for (size_t i = 0; i < N; i++) a[i] = b[i] + q * c[i]; }));
    std::printf("check: a[0] = %.1f\n", a[0]);
}
CPP
g++ -std=c++20 -O3 -mavx2 -o "$DIR/stream" "$DIR/stream.cpp"
"$DIR/stream"
rm "$DIR/stream.cpp" "$DIR/stream" && rmdir "$DIR"
