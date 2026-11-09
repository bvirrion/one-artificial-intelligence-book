"""Exercise 6: the duplicated column of s14, with a small ridge added to the normal equations."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s04_nist import load  # noqa: E402

certified, y, p = load("Longley")
mean, spread = p.mean(axis=0), p.std(axis=0)
z = np.column_stack([np.ones(16), (p - mean) / spread])
z = np.column_stack([z, z[:, 1]])                      # standardised price index, twice
for lam in (0.0, 1e-12, 1e-8, 1e-4):
    try:
        b = np.linalg.solve(z.T @ z + lam * np.eye(8), z.T @ y)
        residual = y - z @ b
        print(f"lambda {lam:.0e}: B1 {b[1]: .4f}, B7 {b[7]: .4f}, sum {b[1] + b[7]: .4f}, "
              f"residual SD {np.sqrt(residual @ residual / 9):.4f}")
    except np.linalg.LinAlgError as error:
        print(f"lambda {lam:.0e}: LinAlgError: {error}")
b = np.linalg.lstsq(z[:, :7], y, rcond=None)[0]
print(f"one copy only: B1 {b[1]:.4f}")
