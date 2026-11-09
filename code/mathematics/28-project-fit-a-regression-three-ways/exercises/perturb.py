"""Exercise 7: Filip's y is printed to 4 decimals. Round-off of that size: how far do the coefficients move?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from numpy.polynomial import Polynomial  # noqa: E402
from s01_fitters import digits, fit_svd  # noqa: E402
from s04_nist import load  # noqa: E402

certified, y, p = load("Filip")
x = p[:, 0]
mean, spread = x.mean(), x.std()
t = np.vander((x - mean) / spread, 11, increasing=True)


def fit(values):
    return Polynomial(fit_svd(t, values))(Polynomial([-mean / spread, 1 / spread])).coef


rng = np.random.default_rng(7)
moved = [digits(fit(y + rng.uniform(-0.5e-4, 0.5e-4, size=len(y))), certified) for _ in range(200)]
print(f"200 perturbations of y within half a unit of its last digit: agreement with NIST, "
      f"median {np.median(moved):.2f} digits, worst {np.min(moved):.2f}, best {np.max(moved):.2f}")
se = np.array([298.084530995537, 559.779865474950, 0.896632837373868e-05])
print(f"NIST's standard errors relative to B0, B1, B10: {np.round(se / np.abs(certified[[0, 1, 10]]), 3)}")
