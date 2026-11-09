"""A before and an after. Read the matrix, then check it on every point."""
import numpy as np

before = np.array([
    [0, 0], [1, 0], [1, 2], [2, 2], [2, 3],
    [1, 3], [1, 4], [3, 4], [3, 5], [0, 5],
], dtype=float)
after = np.array([
    [0.0, 0.0], [0.8, 0.6], [-0.4, 2.2], [0.4, 2.8], [-0.2, 3.6],
    [-1.0, 3.0], [-1.6, 3.8], [0.0, 5.0], [-0.6, 5.8], [-3.0, 4.0],
])

print("(1, 0) went to", after[1])
print("(0, 5) went to", after[9])

col1 = after[1]
col2 = after[9] / 5
M = np.column_stack([col1, col2])
print("read off the page:")
print(M)

predicted = (M @ before.T).T
print("worst miss over the ten points:", np.abs(predicted - after).max().round(12))
print("det:", np.linalg.det(M).round(12))
print("angle of the first column:", np.degrees(np.arctan2(col1[1], col1[0])).round(4))
