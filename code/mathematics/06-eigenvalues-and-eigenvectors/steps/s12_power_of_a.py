"""A to the fiftieth power, two ways."""
import numpy as np

A = np.array([[2.0, 1.0],
              [1.0, 3.0]])
k = 50
P = np.eye(2)
for _ in range(k):
    P = P @ A
values, V = np.linalg.eigh(A)
Q = V @ np.diag(values ** k) @ V.T
print("repeated products:", P[0, 0])
print("through eigenvalues:", Q[0, 0])
print("relative gap:", np.abs(P - Q).max() / np.abs(P).max())
print("second eigenvalue to the k, as a share of the first:", (values[0] / values[1]) ** k)
