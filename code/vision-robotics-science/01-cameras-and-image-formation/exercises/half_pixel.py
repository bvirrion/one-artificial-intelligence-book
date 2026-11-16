"""Exercise 5: rays through pixel corners instead of pixel centres."""
import numpy as np
from lab.camera import Camera, Scene, cast, intrinsics, look_at

cam = Camera(intrinsics(56.0, (64, 64)), *look_at((0.0, -4.0, 1.0), (0.0, 0.0, 1.0)), (64, 64))
scene = Scene(spheres=[((0.0, 0.0, 1.0), 0.5, (1.0, 0.2, 0.2), 0.0)], floor=False)
for name, shift in (("centres, u + 0.5", 0.5), ("corners, u", 0.0)):
    u, v = np.meshgrid(np.arange(64) + shift, np.arange(64) + shift)
    xy = (np.stack([u.ravel(), v.ravel()], -1) - 32.0) / 56.0
    d = np.concatenate([xy, np.ones((len(xy), 1))], 1) @ cam.R
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    _, dist = cast(scene, np.broadcast_to(-cam.R.T @ cam.t, d.shape), d)
    hit = np.isfinite(dist).reshape(64, 64)
    rows, cols = np.nonzero(hit)
    print(f"{name:17s}: sphere covers {hit.sum()} pixels, centred at column {cols.mean() + 0.5:.2f},"
          f" row {rows.mean() + 0.5:.2f} (true centre 32.00, 32.00)")
