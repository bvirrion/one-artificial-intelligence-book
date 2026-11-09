"""np.linalg.lstsq should do better: it uses the SVD."""
import numpy as np
from s01_fitters import digits
from s04_nist import load

certified, y, predictors = load("Filip")
x = np.vander(predictors[:, 0], 11, increasing=True)
b, _, rank, s = np.linalg.lstsq(x, y, rcond=None)
print(f"NumPy {np.__version__}")
print(f"digits {digits(b, certified):.2f}, reported rank {rank} of {x.shape[1]} columns")
print(f"smallest singular value / largest {s[-1] / s[0]:.2e}")
print(f"default cut: epsilon * max(rows, columns) = {np.finfo(float).eps * max(x.shape):.2e}")
