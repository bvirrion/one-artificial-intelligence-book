"""Data for the charts: a thousand people, PPV against base rate, Beta posteriors, and two priors."""
from pathlib import Path

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(0)
cells = rng.permutation(1000)
kind = np.zeros(1000, dtype=int)
kind[cells[0]] = 2
kind[cells[1:11]] = 1
with open(OUT / "people.csv", "w") as f:
    f.write("x,y,kind\n")
    for i in range(1000):
        f.write(f"{i % 40},{i // 40},{kind[i]}\n")

ratio = 0.99 / 0.01
shared = 0.99 ** 2 / (0.008 + 0.992 * 0.002 ** 2)
with open(OUT / "ppv.csv", "w") as f:
    f.write("prior,one,two,shared\n")
    for prior in np.logspace(-5, 0, 201)[:-1]:
        odds = prior / (1 - prior)
        values = [odds * r / (1 + odds * r) for r in (ratio, ratio ** 2, shared)]
        f.write(f"{prior:.6g}," + ",".join(f"{v:.5f}" for v in values) + "\n")

rng = np.random.default_rng(4)
flips = rng.random(10_000) < 0.7
grid = np.linspace(0, 1, 401)
with open(OUT / "posteriors.csv", "w") as f:
    marks = (0, 1, 5, 20, 100)
    f.write("p," + ",".join(f"n{n}" for n in marks) + "\n")
    for v in grid:
        row = [beta.pdf(v, 1 + flips[:n].sum(), 1 + n - flips[:n].sum()) for n in marks]
        f.write(f"{v:.4f}," + ",".join(f"{r:.4f}" for r in row) + "\n")
with open(OUT / "priors.csv", "w") as f:
    f.write("n,weak,strong\n")
    for n in sorted({int(v) for v in np.logspace(0, 4, 120)}):
        h = flips[:n].sum()
        f.write(f"{n},{(1 + h) / (2 + n):.5f},{(50 + h) / (100 + n):.5f}\n")
