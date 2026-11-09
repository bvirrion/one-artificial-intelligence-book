"""Rotate then shear, against shear then rotate."""
import numpy as np

t = np.radians(30)
R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
S = np.array([[1.0, 0.75], [0.0, 1.0]])
print("R @ S =")
print((R @ S).round(4))
print("S @ R =")
print((S @ R).round(4))
corner = np.array([3.0, 5.0])
print("corner, shear then rotate:", (R @ S @ corner).round(4))
print("corner, rotate then shear:", (S @ R @ corner).round(4))
print("determinants:", np.linalg.det(R @ S).round(4), np.linalg.det(S @ R).round(4))
