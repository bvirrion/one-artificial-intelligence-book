"""What a matrix does to a circle: sweep the angles and record the stretch."""
import numpy as np

A = np.array([[2.0, 1.0],
              [0.0, 1.5]])
angles = np.linspace(0, np.pi, 3601)
circle = np.column_stack([np.cos(angles), np.sin(angles)])
stretch = np.linalg.norm(circle @ A.T, axis=1)
print("longest stretch:", stretch.max().round(4), "at", np.degrees(angles[stretch.argmax()]).round(2), "degrees")
print("shortest stretch:", stretch.min().round(4), "at", np.degrees(angles[stretch.argmin()]).round(2), "degrees")
gap = abs(angles[stretch.argmax()] - angles[stretch.argmin()])
print("angle between those two directions:", np.degrees(gap).round(2))

U, S, Vh = np.linalg.svd(A)
print("S:", S.round(4))
print("Vh =")
print(Vh.round(4))
print("U =")
print(U.round(4))
print("first row of Vh, as an angle:", np.degrees(np.arctan2(Vh[0, 1], Vh[0, 0])).round(2) % 180)
