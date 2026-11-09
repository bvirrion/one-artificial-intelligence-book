"""Exercise 7: gradient descent stopped at t steps against ridge at s_max^2 ln 2 / t."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s08_features import KS, data, error, features, min_norm  # noqa: E402
from s11_gradient import descend  # noqa: E402

if __name__ == "__main__":
    x, y, test_x, test_y = data()
    targets, t = torch.eye(10, dtype=torch.float64)[y], 1_000
    print(f"features k   ridge s_max^2 ln 2 / {t:,}   test error: descent   ridge")
    for k in KS:
        if k > 4_000:
            continue
        phi = features(x, k)
        stopped, s = descend(phi, targets, t)
        ridge = s[0].item() ** 2 * math.log(2) / t
        ridged, _ = min_norm(phi, targets, ridge)
        print(f"{k:10,d}{ridge:27.1f}{error(stopped, k, test_x, test_y):22.3f}"
              f"{error(ridged, k, test_x, test_y):8.3f}")
