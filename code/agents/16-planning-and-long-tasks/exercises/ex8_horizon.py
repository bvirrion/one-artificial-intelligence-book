"""Exercise 8: each strategy's 50 % horizon, in steps, the way Kwa et al. measure a model's:
p(right) = 1 / (1 + exp(-b (log h - log n))), fitted by maximum likelihood to horizon.csv
(200 runs a point)."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(HERE.parents[2] / "figdata/agents" / HERE.name / "horizon.csv",
                                encoding="utf8")))
n = np.array([float(r["steps"]) for r in rows])
for name in ("plan", "replan", "check"):
    right = np.array([float(r[name]) for r in rows]) * 200
    best = None
    for log_h in np.linspace(0, 8, 801):
        for b in np.linspace(0.1, 5, 99):
            p = np.clip(1 / (1 + np.exp(-b * (log_h - np.log(n)))), 1e-9, 1 - 1e-9)
            ll = (right * np.log(p) + (200 - right) * np.log(1 - p)).sum()
            if best is None or ll > best[0]:
                best = (ll, log_h, b)
    print(f"{name:7} 50 % horizon {np.exp(best[1]):7.1f} steps, slope {best[2]:.2f}")
