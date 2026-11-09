"""The other operator that multiplies two arrays of the same shape."""
import numpy as np

A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[0.0, 1.0], [1.0, 0.0]])
print("A @ B =")
print(A @ B)
print("A * B =")
print(A * B)
print("A * identity =")
print(A * np.eye(2))
print("A @ identity =")
print(A @ np.eye(2))
