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

v = power(A, np.array([1.0, 0.0]), 50)
print("A @ v:", (A @ v).round(6))
print("v:    ", v.round(6))
print("ratios entry by entry:", ((A @ v) / v).round(6))
rayleigh = v @ A @ v / (v @ v)
print("Rayleigh quotient:", rayleigh.round(6))
print("(5 + sqrt 5) / 2: ", round((5 + np.sqrt(5)) / 2, 6))
