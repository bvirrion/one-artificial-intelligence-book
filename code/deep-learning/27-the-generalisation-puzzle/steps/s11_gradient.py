import math

import torch
from s08_features import KS, data, error, features


def descend(phi, targets, steps):
    """Gradient descent from zero on half the squared error, step 1 / s_max^2, computed
    exactly through the SVD: after t steps the direction of singular value s holds
    1 - (1 - s^2 / s_max^2)^t of its least-squares coefficient."""
    u, s, vh = torch.linalg.svd(phi, full_matrices=False)
    keep = s > s[0] * 1e-12
    u, s, vh = u[:, keep], s[keep], vh[keep]
    held = 1 - (1 - (s / s[0]) ** 2) ** steps
    return vh.T @ ((held / s)[:, None] * (u.T @ targets)), s


if __name__ == "__main__":
    x, y, test_x, test_y = data()
    targets = torch.eye(10, dtype=torch.float64)[y]
    print("features k   test error, 1,000 steps   100,000 steps   steps for 99% of the fit")
    for k in KS:
        if k > 4_000:
            continue
        phi = features(x, k)
        short, s = descend(phi, targets, 1_000)
        long = descend(phi, targets, 100_000)[0]
        needed = math.log(0.01) / math.log1p(-(s[-1] / s[0]).item() ** 2)
        print(f"{k:10,d}{error(short, k, test_x, test_y):20.3f}"
              f"{error(long, k, test_x, test_y):19.3f}{needed:24.2e}")
