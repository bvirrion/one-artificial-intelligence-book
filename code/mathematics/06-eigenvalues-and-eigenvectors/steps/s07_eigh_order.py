"""eigh for symmetric matrices. Which end is the largest?"""
import numpy as np

A = np.array([[2.0, 1.0, 0.0],
              [1.0, 3.0, 1.0],
              [0.0, 1.0, 7.0]])
values, V = np.linalg.eigh(A)
print("eigh values:", values.round(4))
print("first column's value: ", (V[:, 0] @ A @ V[:, 0]).round(4))
print("last column's value:  ", (V[:, -1] @ A @ V[:, -1]).round(4))
top = V[:, 0]
print("taking V[:, 0] as the top direction, A @ top / top:", ((A @ top) / top).round(4))
print("eig on another matrix:", np.linalg.eig(np.diag([3.0, 1.0, 2.0]))[0])
