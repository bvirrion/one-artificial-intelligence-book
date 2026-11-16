"""Linear triangulation with the true cameras: the error of each point in millimetres,
with exact pixels and with 0.5 pixel of noise, by distance from the cameras."""
import numpy as np
from geometry import projection, triangulate, two_views

for noise in (0.0, 0.5):
    v = two_views(n=500, noise=noise)
    X = triangulate(*(projection(c) for c in v.cams), v.uv1, v.uv2)
    err = np.linalg.norm(X - v.points, axis=1) * 1000
    near, far = v.points[:, 1] < 5, v.points[:, 1] > 7
    fmt = ".1e" if noise == 0 else ".0f"
    mm = [format(np.median(e), fmt) for e in (err, err[near], err[far])]
    print(f"noise {noise}: median error {mm[0]} mm; points 4-5 m away {mm[1]} mm,"
          f" 7-8 m away {mm[2]} mm")
