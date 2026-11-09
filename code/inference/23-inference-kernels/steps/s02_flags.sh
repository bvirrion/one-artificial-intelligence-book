# One dot product of 4,096 floats compiled five ways: ns a call, and whether it vectorised.
set -e
DIR=$(mktemp -d)
cat > "$DIR/dot.cpp" <<'CPP'
#include <chrono>
#include <cstdio>
#include <vector>
__attribute__((noipa)) float dot(const float* x, const float* y, int n) {  // opaque to main
    float s = 0;
    for (int i = 0; i < n; i++) s += x[i] * y[i];
    return s;
}
int main() {
    std::vector<float> x(4096), y(4096);
    for (int i = 0; i < 4096; i++) x[i] = 0.001f * (i % 97), y[i] = 0.002f * (i % 89);
    float keep = 0;  // every result is used: step 3 shows why
    auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < 100000; r++) keep += dot(x.data(), y.data(), 4096);
    std::chrono::duration<double, std::nano> took = std::chrono::steady_clock::now() - start;
    float last = dot(x.data(), y.data(), 4096);
    std::printf("%7.1f ns a call, dot %.7f", took.count() / 100000, last);
    return keep < 0;  // keep is read, so no call can be dropped
}
CPP
ASSOC="-fassociative-math -fno-signed-zeros -fno-trapping-math"
HASWELL="-O3 -march=haswell"
for flags in "-O2" "-O3" "$HASWELL" "$HASWELL $ASSOC" "$HASWELL -ffast-math"; do
    g++ $flags -fopt-info-vec-optimized -o "$DIR/dot" "$DIR/dot.cpp" 2> "$DIR/report"
    name=${flags/$ASSOC/-fassociative-math}
    vectorised=no
    if grep -q "dot.cpp:6:.*vectorized" "$DIR/report"; then vectorised=yes; fi
    echo "$(printf '%-38s' "$name") $("$DIR/dot"); dot vectorised: $vectorised"
done
rm "$DIR/dot.cpp" "$DIR/dot" "$DIR/report" && rmdir "$DIR"
