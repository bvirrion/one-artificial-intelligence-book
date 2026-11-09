"""Stage 4: Filip, a degree-10 polynomial through 82 points. The normal equations again."""
import numpy as np
from s01_fitters import digits, fit_normal
from s04_nist import load

certified, y, predictors = load("Filip")
x = np.vander(predictors[:, 0], 11, increasing=True)   # columns 1, x, x^2, ..., x^10
print(f"x runs from {predictors.min():.2f} to {predictors.max():.2f}; condition number of X {np.linalg.cond(x):.2e}")
b = fit_normal(x, y)
print("no error, no warning. The answer:")
for k in (0, 1, 10):
    print(f"  B{k:<2} normal {b[k]: .6e}   NIST {certified[k]: .6e}")
print(f"digits {digits(b, certified):.2f}")
