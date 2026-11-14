"""Exercise 5: for each pair of models, how often two independent 100-item draws order them
differently, against the gap between their scores on 400 items."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bench import benchmark  # noqa: E402
from population import matrix, population  # noqa: E402

models = population()
X = np.hstack([matrix(benchmark(seed=s), models) for s in (1, 2)])  # 800 items
rng = np.random.default_rng(0)
s = X.mean(axis=1)
rows = []
for i in range(len(models)):
    for j in range(i + 1, len(models)):
        flips = 0
        for _ in range(400):
            a, b = rng.choice(800, 100, replace=False), rng.choice(800, 100, replace=False)
            flips += np.sign(X[i, a].mean() - X[j, a].mean()) != np.sign(X[i, b].mean() - X[j, b].mean())
        rows.append((abs(s[i] - s[j]), flips / 400, models[i].name, models[j].name))
rows.sort()
for gap, f, a, b in rows[:5] + rows[-2:]:
    print(f"{a:<7} {b:<7} gap {gap:.3f}  orders differ on {f:.2f} of pairs of draws")
gaps, fl = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
print(f"pairs with gap under 0.02: {np.sum(gaps < 0.02)}, mean flip rate {fl[gaps < 0.02].mean():.2f}; "
      f"gap over 0.05: {np.sum(gaps > 0.05)}, mean flip rate {fl[gaps > 0.05].mean():.3f}")
