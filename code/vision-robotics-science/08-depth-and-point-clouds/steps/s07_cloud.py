"""A depth map back-projected to a point cloud: each pixel's ray, scaled to its depth, in
the world's frame; the room's true depths, at 32 x 32."""
import numpy as np
from rooms import camera, rooms

ims, depth = rooms(1, seed=2)
cam = camera()
w, h = cam.size
u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
xy = (np.stack([u.ravel(), v.ravel()], 1) - cam.K[:2, 2]) / np.diag(cam.K)[:2]
in_camera = np.c_[xy, np.ones(len(xy))] * depth[0].reshape(-1, 1)    # X_c = Z (x, y, 1)
points = (in_camera - cam.t) @ cam.R                                  # X = R^T (X_c - t)
colours = ims[0].reshape(3, -1).T
print(f"{len(points)} points with colours {colours.shape}")
low, high = (np.round(b, 2) + 0.0 for b in (points.min(0), points.max(0)))  # no -0.0
print(f"from {low.tolist()} to {high.tolist()} m (x, y, z)")
print(f"points on the floor (|z| < 1 cm): {np.mean(np.abs(points[:, 2]) < 0.01):.0%}")
