"""Exercise 8: the terminal constraint (at rest at step H) with longer horizons, on the 100
starts of s06: how many starts have a solution at all, and how many fail later."""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cartqp import A, B, Q, R, solve  # noqa: E402

P = solve_discrete_are(A, B, Q, R)
starts = np.random.default_rng(14).uniform([-0.6, -2.0], [0.6, 0.0], (100, 2))
for H in (4, 6, 8, 10):
    for terminal in (False, True):
        first, later = 0, 0
        for start in starts:
            x = start.copy()
            for k in range(40):
                out = solve(x, H, P, terminal=terminal)
                if not out.success:
                    later += k > 0
                    break
                first += k == 0
                x = A @ x + B[:, 0] * out.x[0]
        print(f"H = {H:2d}, terminal {'on ' if terminal else 'off'}: {first:3d} starts solved, {later:2d} fail later")
