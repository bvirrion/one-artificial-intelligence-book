import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s01_full import gradient, make_data  # noqa: E402

x, y = make_data()
w, rng = np.zeros(x.shape[1]), np.random.default_rng(21)
full = gradient(x, y, w)
draws = np.array([gradient(x[i], y[i], w) for i in rng.integers(0, len(y), size=(10_000, 32))])
for m in (100, 1_000, 10_000):
    gap = np.linalg.norm(draws[:m].mean(axis=0) - full)
    print(f"average of {m:>6} minibatch gradients: distance to the full gradient {gap:.4f}")
print(f"one minibatch: {np.sqrt(np.mean(np.sum((draws - full) ** 2, axis=1))):.4f} on average (root mean square)")
