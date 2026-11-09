import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s09_project import project_to_simplex  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

rng = np.random.default_rng(27)
worst, zeros = 0.0, 0
for _ in range(1_000):
    v = rng.normal(0, 1, 5)
    p = project_to_simplex(v)
    result = minimize(lambda q, v=v: 0.5 * np.sum((q - v) ** 2), np.full(5, 0.2), bounds=[(0, 1)] * 5,
                      constraints={"type": "eq", "fun": lambda q: q.sum() - 1}, options={"ftol": 1e-14})
    worst = max(worst, np.abs(p - result.x).max())
    zeros += np.sum(p == 0)
print(f"1,000 random vectors in 5 dimensions: largest difference from scipy {worst:.1e}; "
      f"share of coordinates set to exactly 0: {zeros / 5_000:.3f}")
v = np.array([0.9, 0.6, -0.2, 0.1])
print(f"v = {v}: projection {project_to_simplex(v)}")
