"""Weekend problem: measuring a building from two holiday photos. Part I: the epipolar
line of a corner when the second photo is taken a step to the right with no turn. Part II:
RANSAC draws. Part III: depth error against baseline, and the depth-error rule. Part IV:
the scale from one known length."""
import _load  # noqa: F401
import numpy as np
from geometry import K, essential, normalised, projection, triangulate, two_view_pose, views

Ki = np.linalg.inv(K)
F = Ki.T @ essential(np.eye(3), np.array([-1.0, 0, 0])) @ Ki
line = F @ np.array([400.0, 120.0, 1.0])
print(f"Part I: F = {np.round(F / np.abs(F).max(), 4).tolist()}")
print(f"   line of (400, 120), scaled to 1 on v: {np.round(line / line[1], 4).tolist()}")
for size in (8, 5):
    print(f"Part II: 30% outliers, samples of {size}:"
          f" {int(np.ceil(np.log(0.01) / np.log(1 - 0.7 ** size)))} draws")
noise = 0.5
for b in (0.5, 1.0, 2.0, 4.0):
    pts, cams, (uv1, uv2) = views(n=2000, steps=(0.0, b / 3), noise=noise, scale=3.0, seed=4)
    X = triangulate(projection(cams[0]), projection(cams[1]), uv1, uv2)
    band = np.abs(pts[:, 1] - 18) < 1                        # depth 17 to 19 m
    rms = np.sqrt(np.mean((X[band, 1] - pts[band, 1]) ** 2))
    rule = 18.0 ** 2 / (500 * b) * noise * np.sqrt(2)
    print(f"Part III: baseline {b} m, points 17-19 m away: depth error (rms) {rms:.2f} m;"
          f" rule {rule:.2f} m")
pts, cams, (uv1, uv2) = views(n=50, steps=(0.0, 2.0 / 3), noise=noise, scale=3.0, seed=5)
R, t, X = two_view_pose(normalised(uv1), normalised(uv2))
i, j = np.triu_indices(50, 1)
true = np.linalg.norm(pts[i] - pts[j], axis=1)
for length in (2.0, 9.0):                                  # a door, then a facade
    k = np.argmin(np.abs(true - length))
    s = true[k] / np.linalg.norm(X[i[k]] - X[j[k]])
    rel = np.abs(np.linalg.norm(X[i] - X[j], axis=1) * s / true - 1)
    print(f"Part IV: known length {true[k]:.2f} m; baseline found {s:.2f} m (true 2.00);"
          f" other lengths off by {np.median(rel):.0%} (median), {np.percentile(rel, 90):.0%}"
          f" (90th)")
