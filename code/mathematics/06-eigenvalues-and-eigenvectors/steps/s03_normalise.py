"""Divide by the length at each step. Then try a hundred starts."""
import numpy as np


def power(A, v, steps):
    for _ in range(steps):
        v = A @ v
        v = v / np.linalg.norm(v)
    return v


A = np.array([[2.0, 1.0],
              [1.0, 3.0]])
rng = np.random.default_rng(0)
ends = np.array([power(A, rng.normal(size=2), 50) for _ in range(100)])
ends = ends * np.sign(ends[:, 1])[:, None]
print("first ends:", ends[:3].round(6).tolist())
print("spread over 100 starts:", ends.std(axis=0))
print("direction:", ends.mean(axis=0).round(6))
