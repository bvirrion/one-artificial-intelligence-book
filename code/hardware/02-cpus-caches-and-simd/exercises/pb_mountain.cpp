// Weekend problem: the memory mountain. For each working set and stride, read one int every `stride` bytes of a
// buffer of `size` bytes, lap after lap, 2^26 reads in all; print the read throughput of the program, in GB/s of
// ints actually read.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

double gbps(const std::vector<int>& a, size_t size, size_t stride, long& sink) {
    size_t n = size / sizeof(int), step = stride / sizeof(int);
    const long reads = 1L << 26;
    long s = 0, done = 0;
    for (size_t i = 0; i < n; i += step) s += a[i];  // one lap to warm the caches
    auto t0 = std::chrono::steady_clock::now();
    while (done < reads) {
        for (size_t i = 0; i < n; i += step) s += a[i];
        done += long(n / step);
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    sink += s;
    return done * sizeof(int) / sec / 1e9;
}

int main() {
    std::vector<int> a((64u << 20) / sizeof(int), 1);
    long sink = 0;
    std::printf("%9s", "size \\ B");
    for (size_t stride = 4; stride <= 256; stride *= 2) std::printf("%7zu", stride);
    std::printf("\n");
    for (size_t size = 16u << 10; size <= (64u << 20); size *= 4) {
        std::printf("%6zu KiB", size >> 10);
        for (size_t stride = 4; stride <= 256; stride *= 2) std::printf("%7.2f", gbps(a, size, stride, sink));
        std::printf("\n");
    }
    std::printf("checksum %ld\n", sink);
}
