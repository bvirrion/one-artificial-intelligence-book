# Exercise 7: call the __restrict saxpy of s11 on overlapping arrays, against the plain one, at -O3 for AVX2.
set -e
DIR=$(mktemp -d)
cat > "$DIR/lie.cpp" <<'CPP'
#include <cstdio>
__attribute__((noipa)) void saxpy(float a, const float* x, float* y, int n) {
    for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i];
}
__attribute__((noipa)) void saxpy_r(float a, const float* __restrict x, float* __restrict y, int n) {
    for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i];
}
int main() {
    float u[33], v[33];
    for (int i = 0; i < 33; i++) u[i] = v[i] = 1.0f;
    saxpy(1.0f, u, u + 1, 32);    // y = x + 1: each element adds the one just written
    saxpy_r(1.0f, v, v + 1, 32);  // the same call, after promising the arrays do not overlap
    std::printf("plain:    ");
    for (int i = 1; i <= 12; i++) std::printf("%3.0f", u[i]);
    std::printf("\nrestrict: ");
    for (int i = 1; i <= 12; i++) std::printf("%3.0f", v[i]);
    std::printf("\n");
}
CPP
g++ -O3 -mavx2 -mfma -o "$DIR/lie" "$DIR/lie.cpp"
"$DIR/lie"
rm "$DIR/lie.cpp" "$DIR/lie" && rmdir "$DIR"
