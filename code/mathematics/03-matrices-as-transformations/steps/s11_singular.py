"""A map that flattens everything onto a line, and what asking to undo it does."""
import numpy as np

F = np.array([
    [0, 0], [1, 0], [1, 2], [2, 2], [2, 3],
    [1, 3], [1, 4], [3, 4], [3, 5], [0, 5],
], dtype=float)

M = np.array([[1.0, 2.0],
              [2.0, 4.0]])
flat = (M @ F.T).T
print("det:", np.linalg.det(M))
print("flat[:, 1] / flat[:, 0] for the points off the origin:")
print((flat[1:, 1] / flat[1:, 0]).round(4))
print("two different points, one image:", M @ np.array([2.0, 0.0]), M @ np.array([0.0, 1.0]))
print(np.linalg.inv(M))
