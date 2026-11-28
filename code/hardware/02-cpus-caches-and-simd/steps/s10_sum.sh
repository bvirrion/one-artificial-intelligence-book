# A sum of 4,096 floats, compiled for AVX2 with and without -ffast-math: the time of a call,
# the sum, and the instructions of the loop's body.
set -e
DIR=$(mktemp -d)
cat > "$DIR/sum.cpp" <<'CPP'
#include <chrono>
#include <cstdio>
#include <vector>
__attribute__((noipa)) float sum(const float* x, int n) {
    float s = 0;
    for (int i = 0; i < n; i++) s += x[i];
    return s;
}
int main() {
    std::vector<float> x(4096);
    for (int i = 0; i < 4096; i++) x[i] = 1.0f / (i + 1);  // its rounding depends on the order
    float s = 0, keep = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 100000; r++) keep += s = sum(x.data(), 4096);
    std::chrono::duration<double, std::nano> took = std::chrono::steady_clock::now() - t0;
    std::printf("%6.1f ns a call, sum %.7f", took.count() / 1e5, s);
    return keep < 0;
}
CPP
for flags in "-O3 -mavx2" "-O3 -mavx2 -ffast-math"; do
    g++ $flags -o "$DIR/sum" "$DIR/sum.cpp"
    echo "$(printf '%-24s' "$flags") $("$DIR/sum")"
    objdump -d --no-show-raw-insn "$DIR/sum" | awk '/<_Z3sumPKfi>:/,/ret/' > "$DIR/asm"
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
rm "$DIR/sum.cpp" "$DIR/sum" "$DIR/asm" && rmdir "$DIR"
