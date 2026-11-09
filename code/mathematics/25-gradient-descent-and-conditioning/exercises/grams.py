import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s06_least_squares import least_squares  # noqa: E402
from s07_units import people  # noqa: E402

x, y = people()
for name, scale in (("grams", 1.0), ("kilograms", 1e-3), ("tonnes", 1e-6)):
    z = x * np.array([1.0, 1.0, scale])
    c = np.linalg.eigvalsh(least_squares(z, y)[2])
    print(f"mass in {name:>9}: largest curvature {c[-1]:.4g}   k = {c[-1] / c[0]:.4g}")
ones = np.ones((len(y), 1))
centred = np.hstack([ones, x[:, 1:] - x[:, 1:].mean(axis=0)])
scaled = np.hstack([ones, x[:, 1:] / x[:, 1:].std(axis=0)])
for name, z in (("centred, not scaled", centred), ("scaled, not centred", scaled)):
    c = np.linalg.eigvalsh(least_squares(z, y)[2])
    print(f"{name:>20}: k = {c[-1] / c[0]:.4g}")
