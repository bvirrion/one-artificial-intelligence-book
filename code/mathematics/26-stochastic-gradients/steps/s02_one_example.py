"""The gradient of one example: noisy, but right on average."""
import numpy as np
from s01_full import gradient, make_data

x, y = make_data()
w = np.zeros(x.shape[1])
full = gradient(x, y, w)
each = 2 * x * (x @ w - y)[:, None]
print(f"mean of the {len(y):,} example gradients minus the full gradient: {np.abs(each.mean(axis=0) - full).max():.1e}")
cosines = each @ full / np.linalg.norm(each, axis=1) / np.linalg.norm(full)
print(f"length of the full gradient {np.linalg.norm(full):.2f}; of one example's, median "
      f"{np.median(np.linalg.norm(each, axis=1)):.2f}")
print(f"cosine with the full gradient: median {np.median(cosines):.2f}, pointing uphill {np.mean(cosines < 0):.0%}")
