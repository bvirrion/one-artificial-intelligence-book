"""The inverse by formula and by NumPy; a rotation's inverse is its transpose."""
import numpy as np

F = np.array([
    [0, 0], [1, 0], [1, 2], [2, 2], [2, 3],
    [1, 3], [1, 4], [3, 4], [3, 5], [0, 5],
], dtype=float)


def inverse2(M):
    a, b, c, d = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
    det = a * d - b * c
    return np.array([[d, -b], [-c, a]]) / det


M = np.array([[2.0, 1.0], [0.5, 1.5]])
Minv = inverse2(M)
print(Minv)
print("largest gap to np.linalg.inv:", np.abs(Minv - np.linalg.inv(M)).max())
there = (M @ F.T).T
back = (Minv @ there.T).T
print("F recovered, worst error:", np.abs(back - F).max())

t = np.radians(30)
R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
print("R.T @ R =")
print(R.T @ R)
print("largest gap between R.T and inv(R):", np.abs(R.T - np.linalg.inv(R)).max())
