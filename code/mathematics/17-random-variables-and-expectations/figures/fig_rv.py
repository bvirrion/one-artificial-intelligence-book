"""Data for the charts: the common families, and running means under a light and a heavy tail."""
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

with open(OUT / "dice.csv", "w") as f:
    f.write("value,p\n")
    for value in range(2, 13):
        f.write(f"{value},{(6 - abs(7 - value)) / 36:.5f}\n")

with open(OUT / "binomial.csv", "w") as f:
    f.write("k,p\n")
    for k in range(0, 21):
        f.write(f"{k},{math.comb(20, k) * 0.3 ** k * 0.7 ** (20 - k):.5f}\n")

with open(OUT / "poisson.csv", "w") as f:
    f.write("k,p\n")
    for k in range(0, 13):
        f.write(f"{k},{math.exp(-3) * 3 ** k / math.factorial(k):.5f}\n")

with open(OUT / "exponential.csv", "w") as f:
    f.write("x,p\n")
    for x in np.linspace(0, 2, 81):
        f.write(f"{x:.3f},{3 * math.exp(-3 * x):.5f}\n")

with open(OUT / "categorical.csv", "w") as f:
    f.write("k,p\n0,0.6\n1,0.3\n2,0.1\n")

rng = np.random.default_rng(11)
n = 1_000_000
normal = rng.normal(1, 1, size=n).cumsum() / np.arange(1, n + 1)
rng.pareto(1.5, size=n)  # the middle column of the step, so that these are the step's rows
heavy = (rng.pareto(0.9, size=n) + 1).cumsum() / np.arange(1, n + 1)
keep = sorted({int(v) for v in np.logspace(1, 6, 300)})
with open(OUT / "running.csv", "w") as f:
    f.write("n,normal,heavy\n")
    for i in keep:
        f.write(f"{i},{normal[i - 1]:.5f},{heavy[i - 1]:.5f}\n")
