"""The horizon: the same controller looking 2 to 6, 10 and 20 steps ahead. A short horizon
does not see the wall until the cart is too close and too fast to stop before it; the
quadratic program then has no solution, and the solver says so."""
import numpy as np
from cartqp import A, B, Q, R, solve
from scipy.linalg import solve_discrete_are

P = solve_discrete_are(A, B, Q, R)
for H in (2, 3, 4, 5, 6, 10, 20):
    x, closest, failed = np.array([0.0, -1.8]), 0.0, None
    for k in range(60):
        out = solve(x, H, P)
        if not out.success:
            failed = (k, x.copy(), out.message)
            break
        x = A @ x + B[:, 0] * out.x[0]
        closest = min(closest, x[0])
    if failed:
        k, x, message = failed
        print(f"H = {H:2d}: no solution at step {k}, cart at {x[0]:+.3f} m, "
              f"moving {x[1]:+.2f} m/s")
        print(f"        SLSQP: {message}")
    else:
        print(f"H = {H:2d}: every step solved; furthest left {closest:+.3f} m")
