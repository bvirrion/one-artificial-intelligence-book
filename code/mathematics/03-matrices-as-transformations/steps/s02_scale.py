"""The letter F as an array of points, one point per row."""
import numpy as np

F = np.array([
    [0, 0], [1, 0], [1, 2], [2, 2], [2, 3],
    [1, 3], [1, 4], [3, 4], [3, 5], [0, 5],
], dtype=float)

print("shape:", F.shape)
print("first three points:")
print(F[:3])
print("top right corner:", F[8])

doubled = []
for x, y in F:
    new_x = 2.0 * x
    new_y = 0.5 * y
    doubled.append([new_x, new_y])
doubled = np.array(doubled)
print("corner after the two lines of arithmetic:", doubled[8])
