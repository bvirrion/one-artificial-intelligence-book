"""Exercise 6: the warm-up's effect over 20 seeds with an interval over seeds only, and with
one that also resamples the 300 images, as a statement about new digits."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from digits import CONTROL, RECIPE, runs, same  # noqa: E402

new = np.array([[c == "1" for c in b] for b in runs(RECIPE, same(20))], dtype=float)
old = np.array([[c == "1" for c in b] for b in runs(CONTROL, same(20))], dtype=float)
diff = 100 * (new - old)  # 20 seeds x 300 images, in points
rng = np.random.default_rng(0)
seeds_only, both = [], []
for _ in range(4000):
    s = rng.integers(0, 20, 20)
    i = rng.integers(0, 300, 300)
    seeds_only.append(diff[s].mean())
    both.append(diff[np.ix_(s, i)].mean())
for name, x in (("seeds only", seeds_only), ("seeds and images", both)):
    low, high = np.percentile(x, [2.5, 97.5])
    print(f"{name:<17} {diff.mean():+.2f} [{low:+.2f}, {high:+.2f}] points, "
          f"width {high - low:.2f}")
