"""Exercise 8.3: -ffast-math is fast because it lets the compiler reorder the dot product's sum. Write the reordering
by hand, eight running sums, and compile without -ffast-math."""
from common import FAST, SOURCE, build, run

PLAIN = """        float sum = 0;
        for (int j = 0; j < cols; j++) sum += w[j] * x[j];
        y[i] = sum;"""
EIGHT = """        float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int j = 0;
        for (; j + 8 <= cols; j += 8)
            for (int k = 0; k < 8; k++) s[k] += w[j + k] * x[j + k];
        float sum = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
        for (; j < cols; j++) sum += w[j] * x[j];
        y[i] = sum;"""
assert PLAIN in SOURCE
reference, _ = run(build(SOURCE, ["-O2"], "ex3_plain"))
for name, source, flags in (("one sum, -O3 -march=haswell", SOURCE, FAST[:2]),
                            ("eight sums, -O3 -march=haswell", SOURCE.replace(PLAIN, EIGHT), FAST[:2]),
                            ("one sum, with -ffast-math", SOURCE, FAST),
                            ("eight sums, with -ffast-math", SOURCE.replace(PLAIN, EIGHT), FAST)):
    tokens, ms = min((run(build(source, flags, "ex3")) for _ in range(3)), key=lambda r: r[1])
    print(f"{name:32} {ms:.4f} ms per token, tokens as at -O2: {tokens == reference}")
