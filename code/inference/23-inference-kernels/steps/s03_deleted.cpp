// A benchmark the compiler may delete: the dot's result is never used.
#include <chrono>
#include <cstdio>
#include <vector>

float dot(const float* x, const float* y, int n) {
    float s = 0;
    for (int i = 0; i < n; i++) s += x[i] * y[i];
    return s;
}

template <class T> void keep(const T& value) {  // the compiler must assume value is read
    asm volatile("" : : "r,m"(value) : "memory");
}

template <class F> double ns(F f) {  // mean nanoseconds of f over 100,000 calls
    auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < 100000; r++) f();
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start)
               .count() / 100000;
}

int main() {
    std::vector<float> x(4096), y(4096);
    for (int i = 0; i < 4096; i++) x[i] = 0.001f * (i % 97), y[i] = 0.002f * (i % 89);
    double unused = ns([&] { dot(x.data(), y.data(), 4096); });
    double kept = ns([&] { keep(x.data()), keep(dot(x.data(), y.data(), 4096)); });
    std::printf("result unused: %8.1f ns a dot\n", unused);
    std::printf("result kept:   %8.1f ns a dot\n", kept);
}
