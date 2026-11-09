"""Exercise 5: iterate with the inverse, or with a shift, to find other eigenvalues."""
import numpy as np

A = np.array([[2.0, 1.0, 0.0],
              [1.0, 3.0, 1.0],
              [0.0, 1.0, 7.0]])
print("true:", np.linalg.eigvalsh(A).round(6))
start = np.array([1.0, 1.0, 1.0])
for shift in (0.0, 3.0, 8.0):
    M = A - shift * np.eye(3)
    v = start.copy()
    for _ in range(30):
        v = np.linalg.solve(M, v)
        v = v / np.linalg.norm(v)
    print(f"shift {shift}: Rayleigh {v @ A @ v:.6f}")
