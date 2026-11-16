"""Exercise 4: a quadratic penalty against an exact (linear) one. With the 20-step horizon,
where the hard problem always has a solution, how far past the wall does each let the cart go?
The linear penalty uses a slack s >= 0 per step and a cost weight * sum(s), solved by SLSQP."""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cartqp import U_MAX, WALL, A, B, Q, R, qp, solve  # noqa: E402

P = solve_discrete_are(A, B, Q, R)
H = 20


def linear(x0, weight):
    G, F, S, T = qp(H, P)
    free = S @ x0
    out = minimize(lambda z: z[:H] @ G @ z[:H] + 2 * x0 @ F @ z[:H] + weight * z[H:].sum(),
                   np.zeros(2 * H), method="SLSQP",
                   bounds=[(-U_MAX, U_MAX)] * H + [(0, None)] * H,
                   constraints=[{"type": "ineq", "fun": lambda z: free[0::2] + T[0::2] @ z[:H] + z[H:] - WALL}],
                   options={"maxiter": 300, "ftol": 1e-10})
    return out.x[0]


for name, push in (("quadratic, weight 1e2", lambda x: solve(x, H, P, soft=1e2).x[0]),
                   ("quadratic, weight 1e4", lambda x: solve(x, H, P, soft=1e4).x[0]),
                   ("linear, weight 10", lambda x: linear(x, 10.0)),
                   ("linear, weight 100", lambda x: linear(x, 100.0)),
                   ("linear, weight 1000", lambda x: linear(x, 1000.0))):
    x, closest = np.array([0.0, -1.8]), 0.0
    for _ in range(60):
        x = A @ x + B[:, 0] * push(x)
        closest = min(closest, x[0])
    print(f"{name}: furthest left {closest:+.4f} m, {max(0.0, WALL - closest) * 1000:.1f} mm past the wall")
