"""The same quantity entered twice: Longley's price index, once as an index (1954 = 100) and once as a ratio."""
import numpy as np
from s01_fitters import fit_normal, fit_svd
from s04_nist import load

certified, y, predictors = load("Longley")
x = np.column_stack([np.ones(len(y)), predictors, predictors[:, 0] / 100])   # column 7 = column 1 / 100
print(f"condition number {np.linalg.cond(x):.1e}")
for name, b in (("normal", fit_normal(x, y)), ("svd", fit_svd(x, y))):
    print(f"{name:>6}: B1 {b[1]: .6e}, B7 {b[7]: .6e}, B1 + B7/100 = {b[1] + b[7] / 100:.10f}")
print(f"  NIST: B1 = {certified[1]:.10f}")
try:
    fit_normal(np.column_stack([x[:, :7], x[:, 1]]), y)
except np.linalg.LinAlgError as error:
    print(f"an exact copy of column 1 instead: LinAlgError: {error}")
