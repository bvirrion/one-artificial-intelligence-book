"""Two maps, one after the other, point by point."""
import numpy as np

t = np.radians(30)
A = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
B = np.array([[1.0, 0.75], [0.0, 1.0]])
F = np.array([
    [0, 0], [1, 0], [1, 2], [2, 2], [2, 3],
    [1, 3], [1, 4], [3, 4], [3, 5], [0, 5],
], dtype=float)

corner = F[8]
print("shear first:", (B @ corner).round(4))
print("then rotate:", (A @ (B @ corner)).round(4))

C = A @ B
print("A @ B =")
print(C.round(4))
print("in one go:  ", (C @ corner).round(4))
print("first column of C: ", C[:, 0].round(4))
print("A @ first of B:    ", (A @ B[:, 0]).round(4))
print("second column of C:", C[:, 1].round(4))
print("A @ second of B:   ", (A @ B[:, 1]).round(4))
