"""Rescue by rescaling: fit in a better-scaled variable, then translate the answer back to powers of x."""
import numpy as np
from numpy.polynomial import Polynomial
from s01_fitters import digits, fit_normal, fit_svd
from s04_nist import load

certified, y, predictors = load("Filip")
x = predictors[:, 0]
raw = np.vander(x, 11, increasing=True)
norms = np.linalg.norm(raw, axis=0)
b, _, rank, _ = np.linalg.lstsq(raw / norms, y, rcond=None)   # each column scaled to length 1
print(f"columns of length 1: condition {np.linalg.cond(raw / norms):.2e}, lstsq rank {rank}, "
      f"digits {digits(b / norms, certified):.2f}")

mean, spread = x.mean(), x.std()
t = np.vander((x - mean) / spread, 11, increasing=True)        # powers of t = (x - mean) / spread
print(f"powers of t: condition {np.linalg.cond(t):.2e}")
for name, b in (("normal", fit_normal(t, y)), ("svd", fit_svd(t, y))):
    residual = y - t @ b
    in_x = Polynomial(b)(Polynomial([-mean / spread, 1 / spread])).coef   # the same polynomial, in powers of x
    print(f"{name:>6}: residual SD {np.sqrt(residual @ residual / (82 - 11)):.15e}, "
          f"translated back: digits {digits(in_x, certified):.2f}")
print(f"  NIST: residual SD {0.334801051324544e-02:.15e}")
