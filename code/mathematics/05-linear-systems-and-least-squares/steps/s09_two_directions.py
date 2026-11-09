"""Project on two directions: the same right angle gives two equations."""
import numpy as np

y = np.array([3.0, 1.0, 2.0, 5.0])
A = np.array([[1.0, 0.0],
              [1.0, 1.0],
              [1.0, 2.0],
              [1.0, 3.0]])

x = np.linalg.solve(A.T @ A, A.T @ y)
r = y - A @ x
print("x:", x)
print("residual:", r)
print("A.T @ r:", A.T @ r)
rng = np.random.default_rng(0)
best = np.linalg.norm(r)
others = [np.linalg.norm(y - A @ (x + 0.3 * rng.normal(size=2))) for _ in range(5)]
print("length of r:", best.round(4), " nearby choices:", np.round(others, 4))
