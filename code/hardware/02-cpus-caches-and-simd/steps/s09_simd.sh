# One saxpy loop, y = a x + y over 4,096 floats, compiled without vectorisation and then for
# AVX2 with FMA: the time of a call, and the instructions of the loop's body.
set -e
DIR=$(mktemp -d)
cat > "$DIR/saxpy.cpp" <<'CPP'
#include <chrono>
#include <cstdio>
#include <vector>
__attribute__((noipa)) void saxpy(float a, const float* x, float* y, int n) {
    for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i];
}
int main() {
    std::vector<float> x(4096, 1.0f), y(4096, 0.0f);
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 100000; r++) saxpy(1e-5f, x.data(), y.data(), 4096);
    std::chrono::duration<double, std::nano> took = std::chrono::steady_clock::now() - t0;
    double ns = took.count() / 1e5;
    std::printf("%6.1f ns a call, %.3f ns an element, y[0] = %.4f", ns, ns / 4096, y[0]);
}
CPP
for flags in "-O2 -fno-tree-vectorize" "-O3 -mavx2 -mfma"; do
    g++ $flags -o "$DIR/saxpy" "$DIR/saxpy.cpp"
    echo "$(printf '%-24s' "$flags") $("$DIR/saxpy")"
    objdump -d --no-show-raw-insn "$DIR/saxpy" | awk '/<_Z5saxpyfPKfPfi>:/,/ret/' > "$DIR/asm"
    # the hot loop: from the target of the first backward jump to the jump
    python - "$DIR/asm" <<'PY'
import re, sys
rows = [r.split(":", 1) for r in open(sys.argv[1]) if re.match(r"\s+[0-9a-f]+:", r)]
code = [(int(a, 16), i.strip()) for a, i in rows]
for at, ins in code:
    jump = re.match(r"j\w+\s+([0-9a-f]+) <", ins)
    if jump and int(jump.group(1), 16) < at:
        for a, i in code:
            if int(jump.group(1), 16) <= a <= at:
                print("    " + re.sub(r"\s+", " ", re.sub(r"\s*<[^>]*>", "", i)))
        break
PY
done
rm "$DIR/saxpy.cpp" "$DIR/saxpy" "$DIR/asm" && rmdir "$DIR"
