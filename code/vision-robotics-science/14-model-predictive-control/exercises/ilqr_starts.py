"""Exercise 5: iLQR on the 100-step swing-up from ten random initial plans (uniform torques in
[-2, 2]) and from zeros; the cost each converges to, against collocation's 295.3."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from ilqrkit import ilqr  # noqa: E402

costs = []
for seed in range(10):
    start = np.random.default_rng(seed).uniform(-2, 2, 100)
    _, history, converged = ilqr([np.pi, 0.0], start, iterations=300)
    costs.append(history[-1])
    print(f"seed {seed}: cost {history[-1]:6.1f} after {len(history) - 1:3d} iterations, converged {converged}")
print(f"best {min(costs):.1f}, median {np.median(costs):.1f}, worst {max(costs):.1f}")
