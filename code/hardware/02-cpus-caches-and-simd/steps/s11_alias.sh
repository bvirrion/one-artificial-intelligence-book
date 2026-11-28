# The saxpy of s09, called on two separate arrays and then on overlapping ones, compiled for
# AVX2: what the compiler says it did, and what each call costs. Then the same with __restrict.
set -e
DIR=$(mktemp -d)
cat > "$DIR/alias.cpp" <<'CPP'
#include <chrono>
#include <cstdio>
#include <vector>
__attribute__((noipa)) void saxpy(float a, const float* x, float* y, int n) {
    for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i];
}
__attribute__((noipa))
void saxpy_r(float a, const float* __restrict x, float* __restrict y, int n) {
    for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i];
}
template <class F> double ns(F f) {
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 100000; r++) f();
    std::chrono::duration<double, std::nano> took = std::chrono::steady_clock::now() - t0;
    return took.count() / 1e5;
}
int main() {
    std::vector<float> x(4097, 1.0f), y(4096, 0.0f);
    float *p = x.data(), *q = y.data();
    double apart = ns([&] { saxpy(1e-5f, p, q, 4096); });
    double overlap = ns([&] { saxpy(1e-5f, p, p + 1, 4096); });
    double promised = ns([&] { saxpy_r(1e-5f, p, q, 4096); });
    std::printf("saxpy, separate arrays:    %6.1f ns a call\n", apart);
    std::printf("saxpy, y = x + 1:          %6.1f ns a call\n", overlap);
    std::printf("saxpy_r, separate arrays:  %6.1f ns a call\n", promised);
}
CPP
g++ -O3 -mavx2 -mfma -fopt-info-vec-optimized -o "$DIR/alias" "$DIR/alias.cpp" 2>&1 |
    grep -E "alias.cpp:(5|9):" | sed "s|$DIR/||" | sort -u
"$DIR/alias"
rm "$DIR/alias.cpp" "$DIR/alias" && rmdir "$DIR"
