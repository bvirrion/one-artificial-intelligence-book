"""Model predictive control of the cart. At every step, solve the quadratic program over the
next 20 steps (2 s), with the wall as a constraint and the Riccati solution as the terminal
weight; apply the first force; repeat, for 6 s."""
import numpy as np
from cartqp import WALL, A, B, Q, R, solve
from scipy.linalg import solve_discrete_are

P = solve_discrete_are(A, B, Q, R)
x, closest, strongest = np.array([0.0, -1.8]), 0.0, 0.0
for k in range(60):
    out = solve(x, 20, P)
    if not out.success:
        print(f"step {k}: the solver failed: {out.message}")
        break
    x = A @ x + B[:, 0] * out.x[0]
    closest, strongest = min(closest, x[0]), max(strongest, abs(out.x[0]))
print(f"furthest left {closest:.3f} m (wall at {WALL}); largest force {strongest:.2f} N")
print(f"after 6 s: position {x[0]:+.3f} m, speed {x[1]:+.3f} m/s")
