# Exercise 23.6: a check for a NaN in the logits, compiled three ways. Which flags keep it?
set -e
DIR=$(mktemp -d)
cat > "$DIR/nan.cpp" <<'CPP'
#include <cmath>
#include <cstdio>
#include <cstdlib>
__attribute__((noipa)) bool any_nan(const float* x, int n) {
    for (int i = 0; i < n; i++)
        if (std::isnan(x[i])) return true;
    return false;
}
int main(int argc, char**) {
    float logits[4] = {1.5f, -2.0f, 0.25f, 3.0f};
    logits[2] = std::sqrt(-float(argc));  // a NaN the compiler cannot see coming
    std::printf("logit 2 prints as %f; the check says %s\n", logits[2],
                any_nan(logits, 4) ? "NaN found" : "all finite");
}
CPP
ASSOC="-fassociative-math -fno-signed-zeros -fno-trapping-math"
for flags in "-O2" "-O3 -march=haswell $ASSOC" "-O3 -march=haswell -ffast-math"; do
    g++ $flags -o "$DIR/nan" "$DIR/nan.cpp"
    echo "$(printf '%-38s' "${flags/$ASSOC/-fassociative-math}") $("$DIR/nan")"
done
rm "$DIR/nan.cpp" "$DIR/nan" && rmdir "$DIR"
