# The peak of one core: AVX2 fused multiply-adds on K independent accumulators of eight floats,
# no memory traffic at all. One accumulator waits for its own previous result every time.
set -e
DIR=$(mktemp -d)
cat > "$DIR/peak.cpp" <<'CPP'
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
template <int K> void run(long iters) {
    double best = 1e30;
    float total = 0;
    for (int r = 0; r < 5; r++) {
        __m256 acc[K], m = _mm256_set1_ps(0.999999f), a = _mm256_set1_ps(1e-6f);
        for (int k = 0; k < K; k++) acc[k] = _mm256_set1_ps(float(k));
        auto t0 = std::chrono::steady_clock::now();
        for (long i = 0; i < iters; i++)
            for (int k = 0; k < K; k++) acc[k] = _mm256_fmadd_ps(acc[k], m, a);  // acc * m + a
        std::chrono::duration<double> took = std::chrono::steady_clock::now() - t0;
        best = std::min(best, took.count());
        for (int k = 0; k < K; k++) total += _mm256_cvtss_f32(acc[k]);  // keep the results
    }
    double flops = 2.0 * 8 * K * iters;  // an FMA on eight floats is 16 FLOPs
    std::printf("%2d accumulator(s)  %6.1f GFLOP/s  (check %.3f)\n", K, flops / best / 1e9,
                total / 5);
}
int main() {
    run<1>(1 << 26), run<2>(1 << 26), run<4>(1 << 25), run<8>(1 << 25), run<10>(1 << 25);
}
CPP
g++ -O3 -mavx2 -mfma -o "$DIR/peak" "$DIR/peak.cpp"
"$DIR/peak"
rm "$DIR/peak.cpp" "$DIR/peak" && rmdir "$DIR"
