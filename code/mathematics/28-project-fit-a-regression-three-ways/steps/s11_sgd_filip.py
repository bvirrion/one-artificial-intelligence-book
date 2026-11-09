"""SGD on Filip after the rescaling of s09: stable now, but how far does it get?"""
import numpy as np
from numpy.polynomial import Polynomial
from s01_fitters import digits
from s02_sgd import fit_sgd
from s04_nist import load

certified, y, predictors = load("Filip")
mean, spread = predictors[:, 0].mean(), predictors[:, 0].std()
t = np.vander((predictors[:, 0] - mean) / spread, 11, increasing=True)
curvatures = np.linalg.eigvalsh(2 * t.T @ t / len(y))
print(f"curvatures from {curvatures[0]:.1e} to {curvatures[-1]:.1e}: ratio {curvatures[-1] / curvatures[0]:.1e}")
record = []
fit_sgd(t, y, rate=1.5 / curvatures[-1], epochs=100_000, batch=len(y), record=record)   # full batch
for passes in (1_000, 10_000, 100_000):
    b = record[passes - 1]
    residual = y - t @ b
    in_x = Polynomial(b)(Polynomial([-mean / spread, 1 / spread])).coef
    print(f"{passes:>7,} passes: residual SD {np.sqrt(residual @ residual / 71):.4e}, "
          f"digits {digits(in_x, certified):.2f}")
