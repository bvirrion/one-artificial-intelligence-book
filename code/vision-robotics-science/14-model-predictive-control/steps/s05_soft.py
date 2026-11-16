"""Soft constraints: no hard wall, but a cost of weight times the square of the distance
past it, at each predicted step. The quadratic program always has a solution. The horizon of
3 steps that failed in s04, at three weights."""
import numpy as np
from cartqp import WALL, A, B, Q, R, solve
from scipy.linalg import solve_discrete_are

P = solve_discrete_are(A, B, Q, R)
for weight in (1e2, 1e4, 1e6):
    x, closest, solved = np.array([0.0, -1.8]), 0.0, 0
    for _ in range(60):
        out = solve(x, 3, P, soft=weight)
        solved += out.success
        x = A @ x + B[:, 0] * out.x[0]
        closest = min(closest, x[0])
    print(f"weight {weight:9,.0f}: {solved} of 60 steps solved; furthest left "
          f"{closest:+.3f} m, {max(0.0, WALL - closest) * 100:.1f} cm past the wall")
