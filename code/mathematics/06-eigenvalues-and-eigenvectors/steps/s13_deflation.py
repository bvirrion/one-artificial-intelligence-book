"""The second eigenvector: remove the first, and iterate again."""
import numpy as np


def power(A, v, steps):
    for _ in range(steps):
        v = A @ v
        v = v / np.linalg.norm(v)
    return v


A = np.array([[2.0, 1.0, 0.0],
              [1.0, 3.0, 1.0],
              [0.0, 1.0, 7.0]])
start = np.array([1.0, 1.0, 1.0])
v1 = power(A, start, 200)
l1 = v1 @ A @ v1
D = A - l1 * np.outer(v1, v1)
v2 = power(D, start, 200)
l2 = v2 @ A @ v2
print("top two by power iteration:", l1.round(6), l2.round(6))
print("from eigvalsh:             ", np.linalg.eigvalsh(A).round(6)[::-1][:2])
print("dot of the two vectors:", abs(v1 @ v2) < 1e-9)
