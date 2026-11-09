"""Data for the charts: the error of an estimate against N, and the birthday curve."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(1)
truth = 1 / 6
with open(OUT / "error.csv", "w") as f:
    f.write("n,error,theory\n")
    for n in (100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000):
        estimates = rng.binomial(n, truth, size=2000) / n
        error = np.sqrt(((estimates - truth) ** 2).mean())
        f.write(f"{n},{error:.6e},{np.sqrt(truth * (1 - truth) / n):.6e}\n")

with open(OUT / "birthdays.csv", "w") as f:
    f.write("people,exact\n")
    none = 1.0
    for k in range(0, 71):
        f.write(f"{k},{1 - none:.5f}\n")
        none *= (365 - k) / 365

rng = np.random.default_rng(2)
with open(OUT / "birthdays_sim.csv", "w") as f:
    f.write("people,simulated\n")
    for people in range(5, 71, 5):
        days = np.sort(rng.integers(365, size=(10_000, people)), axis=1)
        f.write(f"{people},{(days[:, 1:] == days[:, :-1]).any(axis=1).mean():.4f}\n")
