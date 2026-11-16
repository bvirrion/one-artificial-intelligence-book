"""Recursive feasibility: 100 random starts heading for the wall, a horizon of 4 steps, with
and without a terminal constraint that the cart be at rest at the horizon's end. A start
counts as feasible if its first problem has a solution; it is then run for 4 s."""
import numpy as np
from cartqp import A, B, Q, R, solve
from scipy.linalg import solve_discrete_are

P = solve_discrete_are(A, B, Q, R)
starts = np.random.default_rng(14).uniform([-0.6, -2.0], [0.6, 0.0], (100, 2))
for terminal in (False, True):
    first, later = 0, 0
    for start in starts:
        x = start.copy()
        for k in range(40):
            out = solve(x, 4, P, terminal=terminal)
            if not out.success:
                later += k > 0
                break
            first += k == 0
            x = A @ x + B[:, 0] * out.x[0]
    print(f"terminal constraint {'on ' if terminal else 'off'}: first problem solved for "
          f"{first} starts; {later} of those fail later")
