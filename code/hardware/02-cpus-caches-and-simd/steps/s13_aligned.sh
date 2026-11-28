# The aligned load _mm256_load_ps requires an address that is a multiple of 32 bytes. Called
# one float past an aligned start, it crashes.
set -e
ulimit -c 0  # no core file when it crashes
DIR=$(mktemp -d)
cat > "$DIR/aligned.cpp" <<'CPP'
#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
__attribute__((noipa, target("avx2"))) float first_sum(const float* x) {
    __m256 v = _mm256_load_ps(x);  // aligned load: x must be a multiple of 32 bytes
    float out[8];
    _mm256_storeu_ps(out, v);
    return out[0] + out[7];
}
int main() {
    float* x = static_cast<float*>(std::aligned_alloc(32, 64 * sizeof(float)));
    for (int i = 0; i < 64; i++) x[i] = float(i);
    std::printf("x at a multiple of 32:  %.0f\n", first_sum(x));
    std::fflush(stdout);  // printed before the crash
    std::printf("x + 1, 4 bytes further: %.0f\n", first_sum(x + 1));
    std::free(x);
}
CPP
g++ -O2 -o "$DIR/aligned" "$DIR/aligned.cpp"
status=$( ("$DIR/aligned" > "$DIR/out"; echo $?) 2> /dev/null )  # no crash notice
cat "$DIR/out"
echo "exit status $status: signal $((status - 128)), SIG$(kill -l $((status - 128)))"
rm "$DIR/aligned.cpp" "$DIR/aligned" "$DIR/out" && rmdir "$DIR"
