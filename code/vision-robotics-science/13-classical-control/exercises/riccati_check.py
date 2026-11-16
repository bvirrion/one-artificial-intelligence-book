"""Exercise 5: the Riccati iteration of controlkit against SciPy's direct solver of the
discrete algebraic Riccati equation, for the pendulum and the cart-pole; and the cost
x0' P x0 against the cost of simulating the linear model under u = -K x."""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from controlkit import dlqr, linearise  # noqa: E402
from lab.rl_control import advance, swing  # noqa: E402

cases = {"pendulum": (lambda x, u: swing(x, u[0])[0], np.zeros(2), np.diag([1.0, 0.1]), 0.001),
         "cart-pole": (lambda x, u: advance(x, u[0]), np.zeros(4), np.diag([1.0, 0.1, 10.0, 0.1]), 0.01)}
for name, (step, x0, Q, r) in cases.items():
    A, B = linearise(step, x0, [0.0])
    R = np.array([[r]])
    K, P, iterations = dlqr(A, B, Q, R)
    exact = solve_discrete_are(A, B, Q, R)
    start = np.full(len(x0), 0.1)
    x, cost = start.copy(), 0.0
    for _ in range(20000):
        u = -K @ x
        cost += x @ Q @ x + u @ R @ u
        x = A @ x + B @ u
    print(f"{name}: {iterations} iterations, largest relative gap to SciPy "
          f"{np.abs(P - exact).max() / np.abs(exact).max():.1e}; x0'Px0 {start @ P @ start:.4f}, "
          f"simulated {cost:.4f}")
    print(f"  closed-loop spectral radius {np.abs(np.linalg.eigvals(A - B @ K)).max():.4f}")
