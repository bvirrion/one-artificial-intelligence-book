"""Exercise: the condition number of two standardised features with correlation rho."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s09_correlated import correlated  # noqa: E402

for rho in (0.5, 0.9, 0.99):
    x, _ = correlated(rho=rho)
    c = np.linalg.eigvalsh(x.T @ x)
    sample = np.corrcoef(x.T)[0, 1]
    print(f"rho = {rho}: sample correlation {sample:.4f}   k = {c[-1] / c[0]:7.2f}   "
          f"(1 + r) / (1 - r) = {(1 + sample) / (1 - sample):7.2f}")
