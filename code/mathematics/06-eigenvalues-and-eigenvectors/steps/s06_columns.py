"""np.linalg.eig returns eigenvectors. In which direction do you read them?"""
import numpy as np

A = np.array([[2.0, 1.0],
              [1.0, 3.0]])
values, V = np.linalg.eig(A)
print("values:", values.round(4))
print("V =")
print(V.round(4))
print("A @ V[:, 1] - values[1] V[:, 1]:", (A @ V[:, 1] - values[1] * V[:, 1]).round(12))
print("A @ V[1, :] - values[1] V[1, :]:", (A @ V[1, :] - values[1] * V[1, :]).round(4))
