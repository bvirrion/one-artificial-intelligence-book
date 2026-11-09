"""Exercise 5: the same degree-10 fit in four bases, each translated back to powers of x."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from numpy.polynomial import (
    Polynomial,  # noqa: E402
    legendre,  # noqa: E402
)
from s01_fitters import digits  # noqa: E402
from s04_nist import load  # noqa: E402
from scipy.linalg import solve_triangular  # noqa: E402


def qr_fit(a, y):
    q, r = np.linalg.qr(a)
    return solve_triangular(r, q.T @ y)


certified, y, p = load("Filip")
x = p[:, 0]
low, high = x.min(), x.max()
mean, spread = x.mean(), x.std()
centre, half = (low + high) / 2, (high - low) / 2
bases = {
    "x": (np.vander(x, 11, increasing=True), lambda b: b),
    "x - mean": (np.vander(x - mean, 11, increasing=True), lambda b: Polynomial(b)(Polynomial([-mean, 1])).coef),
    "(x - mean)/sd": (np.vander((x - mean) / spread, 11, increasing=True),
                      lambda b: Polynomial(b)(Polynomial([-mean / spread, 1 / spread])).coef),
    "Legendre on [-1, 1]": (legendre.legvander((x - centre) / half, 10),
                            lambda b: Polynomial(legendre.leg2poly(b))(Polynomial([-centre / half, 1 / half])).coef),
}
for name, (a, back) in bases.items():
    print(f"{name:>20}: condition {np.linalg.cond(a):.2e}, qr then back to powers of x: "
          f"digits {digits(back(qr_fit(a, y)), certified):.2f}")
