"""How many RANSAC draws: with an inlier share w and samples of 8, one draw is all
inliers with probability w^8, so N draws give at least one with probability 1 - (1 -
w^8)^N. The N for 99 %, checked by simulating draws; then RANSAC kept at 26 draws
while the outliers reach half."""
import numpy as np
from geometry import eight_point, epipolar_error, two_views


def ransac(uv1, uv2, draws, rng):
    best = np.zeros(len(uv1), bool)
    for _ in range(draws):
        pick = rng.choice(len(uv1), 8, replace=False)
        inliers = epipolar_error(eight_point(uv1[pick], uv2[pick]), uv1, uv2) < 1.5
        if inliers.sum() > best.sum():
            best = inliers
    return best


rng = np.random.default_rng(0)
for out in (0.2, 0.3, 0.5):
    N = int(np.ceil(np.log(0.01) / np.log(1 - (1 - out) ** 8)))
    clean = rng.random((2000, N, 8)) > out                # 2,000 runs of N draws each
    hit = clean.all(2).any(1).mean()
    print(f"outliers {out:.0%}: N = {N:4d} draws;"
          f" at least one clean sample in {hit:.1%} of runs")
v, clean = two_views(n=200), two_views(seed=1)
for out in (0.2, 0.5):
    found = 0
    for seed in range(20):
        r = np.random.default_rng(seed)
        bad = r.random(200) < out
        uv2 = np.where(bad[:, None], r.uniform(0, [640, 480], (200, 2)), v.uv2)
        best = ransac(v.uv1, uv2, 26, r)
        F = eight_point(v.uv1[best], uv2[best]) if best.sum() >= 8 else np.eye(3)
        found += epipolar_error(F, clean.uv1, clean.uv2).mean() < 1
    print(f"26 draws at {out:.0%} outliers:"
          f" an estimate within 1 pixel on new points in {found} of 20 runs")
