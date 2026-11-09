"""The same with NumPy, and the check that always goes with it."""
import numpy as np

A = np.array([[2.0, 1.0, -1.0],
              [1.0, 3.0, 2.0],
              [3.0, -1.0, 4.0]])
b = np.array([1.0, 12.0, 11.0])

x = np.linalg.solve(A, b)
print("x:", x)
print("A @ x - b:", A @ x - b)
