"""Multiply a vector by the same matrix, over and over."""
import numpy as np

A = np.array([[2.0, 1.0],
              [1.0, 3.0]])
v = np.array([1.0, 0.0])
for k in range(1, 11):
    v = A @ v
    d = v / np.linalg.norm(v)
    print(f"step {k:>2}: norm {np.linalg.norm(v):>12.3f}, direction ({d[0]:.5f}, {d[1]:.5f})")
