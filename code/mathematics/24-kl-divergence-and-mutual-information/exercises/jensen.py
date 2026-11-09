import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402

rng = np.random.default_rng(4)
for sigma in (0.1, 0.5, 1.0):
    v = rng.lognormal(0.0, sigma, 1_000_000)
    gap = np.log(v.mean()) - np.log(v).mean()
    print(f"sigma = {sigma}: log E[V] - E[log V] = {gap:.4f}   sigma^2 / 2 = {sigma ** 2 / 2:.4f}")
a = np.array([1.0, 4.0, 16.0])
print(f"arithmetic mean {a.mean():.4f} >= geometric mean {np.exp(np.log(a).mean()):.4f}")
