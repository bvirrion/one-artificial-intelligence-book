"""Exercise 8: LQR as dynamic programming. The Bellman backup of a quadratic value x'Px is
the Riccati step; run backwards from P_N = 0 for horizons N, the first gain K_0 approaches
the infinite-horizon gain. Also the cost from 10 degrees on the linear pendulum."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from controlkit import dlqr, linearise  # noqa: E402
from lab.rl_control import swing  # noqa: E402

A, B = linearise(lambda x, u: swing(x, u[0])[0], [0.0, 0.0], [0.0])
Q, R = np.diag([1.0, 0.1]), np.array([[0.001]])
K_inf, P_inf, _ = dlqr(A, B, Q, R)
x0 = np.array([np.radians(10.0), 0.0])
print(f"infinite horizon: K = {K_inf.round(3).ravel().tolist()}, cost from 10 deg {x0 @ P_inf @ x0:.4f}")
for n in (1, 2, 5, 10, 20, 40):
    P = np.zeros((2, 2))
    for _ in range(n):                                   # one Bellman backup per step to go
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        P = Q + A.T @ P @ (A - B @ K)
    print(f"N = {n:2d}: K_0 = {K.round(3).ravel().tolist()}, value from 10 deg {x0 @ P @ x0:.4f}, "
          f"gap to K_inf {np.abs(K - K_inf).max():.2e}")
