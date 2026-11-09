"""A column duplicated, except for a nudge in one entry."""
import numpy as np

A = np.array([[1.0, 1.0],
              [1.0, 1.0]])
b = np.array([2.0, 2.5])
A[1, 1] += 1e-12

x = np.linalg.solve(A, b)
print("A =", A.tolist())
print("x:", x)
print("A @ x - b:", A @ x - b)
print("rank:", np.linalg.matrix_rank(A))

B = A.copy()
B[1, 1] += 1e-12
print("nudge it once more, x:", np.linalg.solve(B, b))
