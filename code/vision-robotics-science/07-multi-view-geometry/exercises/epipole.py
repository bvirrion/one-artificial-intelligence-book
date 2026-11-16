"""Exercise 1: the epipoles of s01's cameras, where each camera's centre appears in the other
view, and the check that every epipolar line of view 2 passes through its epipole."""
import _load  # noqa: F401
import numpy as np
from geometry import K, centre, essential, relative, two_views

v = two_views()
for name, cam, other in (("e2", v.cams[1], v.cams[0]), ("e1", v.cams[0], v.cams[1])):
    x = cam.K @ (cam.R @ centre(other) + cam.t)
    where = "at infinity" if abs(x[2]) < 1e-9 else f"({x[0] / x[2]:.0f}, {x[1] / x[2]:.1f})"
    print(f"{name}: the other camera's centre, depth {x[2]:+.3f} m, seen {where}")
R, t = relative(*v.cams)
F = np.linalg.inv(K).T @ essential(R, t) @ np.linalg.inv(K)
e2 = K @ t / (K @ t)[2]
lines = np.c_[v.uv1, np.ones(50)] @ F.T
gap = np.abs(lines @ e2) / np.linalg.norm(lines[:, :2], axis=1)
print(f"distance of e2 to the 50 epipolar lines: {gap.max():.1e} pixels at most")
