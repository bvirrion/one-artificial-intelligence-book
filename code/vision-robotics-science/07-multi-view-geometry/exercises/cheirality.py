"""Exercise 5: the four poses of E, and the share of points in front of each camera
separately."""
import _load  # noqa: F401
import numpy as np
from geometry import eight_point, normalised, poses, triangulate, two_views

v = two_views()
n1, n2 = normalised(v.uv1), normalised(v.uv2)
P1 = np.c_[np.eye(3), np.zeros(3)]
for k, (R, t) in enumerate(poses(eight_point(n1, n2))):
    X = triangulate(P1, np.c_[R, t], n1, n2)
    print(f"pose {k}: in front of camera 1 {(X[:, 2] > 0).mean():.0%},"
          f" of camera 2 {((X @ R.T + t)[:, 2] > 0).mean():.0%}")
