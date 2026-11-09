"""Stage 3: Longley's 16 years of US economic data. How many certified digits does each fitter get?"""
import numpy as np
from s01_fitters import digits, fit_normal, fit_svd
from s04_nist import load

certified, y, predictors = load("Longley")
x = np.column_stack([np.ones(len(y)), predictors])
print(f"condition number of X     {np.linalg.cond(x):.2e}")
print(f"condition number of X^T X {np.linalg.cond(x.T @ x):.2e}   (1/epsilon = {1 / np.finfo(float).eps:.2e})")
for name, b in (("normal", fit_normal(x, y)), ("svd", fit_svd(x, y)), ("lstsq", np.linalg.lstsq(x, y, rcond=None)[0])):
    print(f"{name:>6}: B1 = {b[1]:.13f}   digits {digits(b, certified):5.2f}")
print(f"  NIST: B1 = {certified[1]:.13f}")
