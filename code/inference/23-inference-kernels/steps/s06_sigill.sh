# Build the dot for AVX-512, a feature this processor lacks, and run it.
set -e
ulimit -c 0  # no core file when it crashes
DIR=$(mktemp -d)
cat > "$DIR/wide.cpp" <<'CPP'
#include <immintrin.h>
#include <cstdio>
int main() {
    float x[16], y[16];
    for (int i = 0; i < 16; i++) x[i] = 0.5f, y[i] = 2.0f;
    __m512 acc = _mm512_fmadd_ps(_mm512_loadu_ps(x), _mm512_loadu_ps(y), _mm512_setzero_ps());
    std::printf("dot %.1f\n", _mm512_reduce_add_ps(acc));
}
CPP
g++ -O2 -mavx512f -o "$DIR/wide" "$DIR/wide.cpp"
echo "built with -mavx512f: the compiler does not ask the processor"
status=$( ("$DIR/wide"; echo $?) 2> /dev/null )  # the shell's crash notice goes nowhere
echo "exit status $status: signal $((status - 128)), SIG$(kill -l $((status - 128)))"
rm "$DIR/wide.cpp" "$DIR/wide" && rmdir "$DIR"
