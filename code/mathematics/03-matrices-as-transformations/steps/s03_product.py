"""The same two lines of arithmetic, written as rows times a vector."""
import numpy as np

F = np.array([
    [0, 0], [1, 0], [1, 2], [2, 2], [2, 3],
    [1, 3], [1, 4], [3, 4], [3, 5], [0, 5],
], dtype=float)

M = np.array([[2.0, 0.0],
              [0.0, 0.5]])


def times(M, v):
    """Each entry of the answer is one row of M, dotted with v."""
    return np.array([row @ v for row in M])


corner = F[8]
print("M has shape", M.shape)
print("by rows:", times(M, corner))
print("with @: ", M @ corner)
print("all ten points:")
print((M @ F.T).T)
