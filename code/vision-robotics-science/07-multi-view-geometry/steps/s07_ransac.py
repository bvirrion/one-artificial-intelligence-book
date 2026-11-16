"""One match in five is wrong (a random pixel). The eight-point algorithm on all matches,
then RANSAC: fit on 8 random matches, count the matches within 1.5 pixels of their
epipolar lines, keep the best fit, refit on its inliers."""
import numpy as np
from geometry import eight_point, epipolar_error, two_views

rng = np.random.default_rng(0)
v = two_views(n=200)
bad = rng.random(200) < 0.2
uv2 = np.where(bad[:, None], rng.uniform(0, [640, 480], (200, 2)), v.uv2)
clean = two_views(seed=1)
F = eight_point(v.uv1, uv2)
print(f"{bad.sum()} wrong matches; all matches: error on new points"
      f" {epipolar_error(F, clean.uv1, clean.uv2).mean():.1f} pixels")
best, iterations = None, int(np.ceil(np.log(1 - 0.99) / np.log(1 - 0.8 ** 8)))
for _ in range(iterations):
    pick = rng.choice(200, 8, replace=False)
    inliers = epipolar_error(eight_point(v.uv1[pick], uv2[pick]), v.uv1, uv2) < 1.5
    if best is None or inliers.sum() > best.sum():
        best = inliers
F = eight_point(v.uv1[best], uv2[best])
print(f"RANSAC, {iterations} draws: {best.sum()} inliers,"
      f" of which {(best & bad).sum()} wrong;"
      f" error on new points {epipolar_error(F, clean.uv1, clean.uv2).mean():.2f} pixels")
