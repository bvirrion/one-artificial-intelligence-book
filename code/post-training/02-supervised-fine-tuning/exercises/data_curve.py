"""Weekend problem: fit a learning curve per family on the cached sweep, predict the data for 0.9, and check it."""
import math
import statistics

from lab.sft import cached
from lab.tasks import FAMILIES

SIZES = (30, 100, 300, 1000, 3000, 10000)


def median_family(n):
    seeds = (1, 2, 3) if n in (30, 300, 3000) else (1,)
    runs = [cached("lab.sft:sft_trial", start="small", n=n, seed=seed) for seed in seeds]
    return {f: statistics.median(r["seen"]["by_family"][f] for r in runs) for f in FAMILIES}


table = {n: median_family(n) for n in SIZES}
print("examples " + " ".join(f"{f:>12}" for f in FAMILIES))
for n in SIZES:
    print(f"{n:>8} " + " ".join(f"{table[n][f]:>12.2f}" for f in FAMILIES))

print("\nfit error = a n^-b on 30, 300 and 3000 examples; n for a score of 0.9; measured at 10000")
for f in FAMILIES:
    pts = [(math.log(n), math.log(max(1 - table[n][f], 0.005))) for n in (30, 300, 3000)]
    mx, my = statistics.mean(p[0] for p in pts), statistics.mean(p[1] for p in pts)
    b = -sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    a = math.exp(my + b * mx)
    need = (a / 0.1) ** (1 / b) if b > 0 else float("inf")
    pred = 1 - a * 10000 ** -b
    print(f"{f:<13} a {a:6.2f}  b {b:5.2f}  n for 0.9 {need:9.2g}  predicted at 10000 {pred:5.2f}"
          f"  measured {table[10000][f]:.2f}")
