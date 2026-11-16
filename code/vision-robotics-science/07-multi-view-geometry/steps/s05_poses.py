"""From E to the camera: four (R, t) fit any essential matrix; only one puts the
points in front of both cameras (the cheirality test). For each, the share of
points in front, and how far it is from the true pose."""
import geometry as g
import numpy as np

v = g.two_views()
n1, n2 = g.normalised(v.uv1), g.normalised(v.uv2)
R_true, t_true = g.relative(*v.cams)
P1 = np.c_[np.eye(3), np.zeros(3)]
for k, (R, t) in enumerate(g.poses(g.eight_point(n1, n2))):
    X = g.triangulate(P1, np.c_[R, t], n1, n2)
    front = ((X[:, 2] > 0) & ((X @ R.T + t)[:, 2] > 0)).mean()
    print(f"pose {k}: in front of both cameras {front:4.0%};"
          f" rotation off by {g.angle(R, R_true):5.1f} degrees;"
          f" t . t_true {t @ t_true / np.linalg.norm(t_true):+.2f}")
