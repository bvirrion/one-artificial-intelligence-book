// The same product, W (8,192 x 8,192) times a batch of B vectors, with W in three formats:
// float32 (fused multiply-adds), int8 (vpmaddubsw, activations up to 127 so that no pair can
// saturate) and int4, two weights per byte, unpacked in registers. In each 32-byte block of a
// row, byte j holds weight j in its low nibble and weight 32 + j in its high nibble, stored as
// w + 8. B = 1 to 64; each row of W is read once and used for all B vectors.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

constexpr int R = 8192, K = 8192;

__attribute__((target("avx2,fma")))
void f32(const float* w, const float* x, float* y, int B) {
    for (int r = 0; r < R; r++)
        for (int b = 0; b < B; b++) {
            const float *wr = w + size_t(r) * K, *xb = x + size_t(b) * K;
            __m256 acc[4] = {};
            for (int k = 0; k < K; k += 32)
#pragma GCC unroll 4
                for (int u = 0; u < 4; u++)
                    acc[u] = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k + 8 * u),
                                             _mm256_loadu_ps(xb + k + 8 * u), acc[u]);
            float lanes[8];
            _mm256_storeu_ps(lanes, _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]),
                                                  _mm256_add_ps(acc[2], acc[3])));
            y[size_t(b) * R + r] = 0;
            for (float v : lanes) y[size_t(b) * R + r] += v;
        }
}

__attribute__((target("avx2")))
int32_t hsum(__m256i v) {
    int32_t lanes[8], s = 0;
    _mm256_storeu_si256((__m256i*)lanes, v);
    for (int32_t l : lanes) s += l;
    return s;
}

__attribute__((target("avx2")))
void i8(const int8_t* w, const uint8_t* x, int32_t* y, int B) {
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = 0; r < R; r++)
        for (int b = 0; b < B; b++) {
            __m256i acc = _mm256_setzero_si256();
            for (int k = 0; k < K; k += 32) {
                __m256i xv = _mm256_loadu_si256((const __m256i*)(x + size_t(b) * K + k));
                __m256i wv = _mm256_loadu_si256((const __m256i*)(w + size_t(r) * K + k));
                __m256i pairs = _mm256_maddubs_epi16(xv, wv);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones));
            }
            y[size_t(b) * R + r] = hsum(acc);
        }
}

__attribute__((target("avx2")))
void i4(const uint8_t* w, const uint8_t* x, int32_t* y, int B) {
    const __m256i ones = _mm256_set1_epi16(1), low = _mm256_set1_epi8(0x0F);
    const __m256i eight = _mm256_set1_epi8(8);
    for (int r = 0; r < R; r++)
        for (int b = 0; b < B; b++) {
            __m256i acc = _mm256_setzero_si256();
            for (int k = 0; k < K; k += 64) {          // 64 weights from 32 bytes
                const uint8_t* wb = w + (size_t(r) * K + k) / 2;
                __m256i packed = _mm256_loadu_si256((const __m256i*)wb);
                __m256i lo = _mm256_sub_epi8(_mm256_and_si256(packed, low), eight);
                __m256i up = _mm256_and_si256(_mm256_srli_epi16(packed, 4), low);
                __m256i hi = _mm256_sub_epi8(up, eight);
                const uint8_t* xb = x + size_t(b) * K + k;
                __m256i p = _mm256_add_epi16(
                    _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)xb), lo),
                    _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(xb + 32)), hi));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, ones));
            }
            y[size_t(b) * R + r] = hsum(acc);
        }
}

template <class F> double best_ms(F f) {
    double best = 1e30;
    for (int rep = 0; rep < 5; rep++) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        best = std::min(best, std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

int main() {
    std::mt19937 gen(0);
    std::uniform_int_distribution<int> w8(-127, 127), w4(-8, 7), act(0, 127);
    std::vector<float> wf(size_t(R) * K), xf(size_t(64) * K), yf(size_t(64) * R);
    std::vector<int8_t> wq(size_t(R) * K);
    std::vector<uint8_t> w4p(size_t(R) * K / 2), xq(size_t(64) * K);
    std::vector<int32_t> yq(size_t(64) * R);
    for (size_t i = 0; i < wq.size(); i++) wq[i] = int8_t(w8(gen)), wf[i] = wq[i] / 127.0f;
    for (auto& v : w4p) {
        int a = w4(gen) + 8, b = w4(gen) + 8;
        v = uint8_t(a | b << 4);                       // low nibble first, then the high one
    }
    for (size_t i = 0; i < xq.size(); i++) xq[i] = uint8_t(act(gen)), xf[i] = xq[i] / 127.0f;
    for (int B : {1, 4, 16, 64}) {
        double tf = best_ms([&] { f32(wf.data(), xf.data(), yf.data(), B); });
        double t8 = best_ms([&] { i8(wq.data(), xq.data(), yq.data(), B); });
        double t4 = best_ms([&] { i4(w4p.data(), xq.data(), yq.data(), B); });
        std::printf("B %2d: float32 %7.2f ms, int8 %7.2f ms (x%4.2f), int4 %7.2f ms (x%4.2f)\n",
                    B, tf, t8, tf / t8, t4, tf / t4);
    }
}
