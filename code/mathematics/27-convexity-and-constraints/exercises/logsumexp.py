import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402

rng = np.random.default_rng(8)
for _ in range(3):
    z = rng.normal(0, 2, 4)
    s = np.exp(z - z.max())
    s = s / s.sum()
    hessian = np.diag(s) - np.outer(s, s)
    print(f"z = {np.round(z, 2)}: eigenvalues {np.round(np.linalg.eigvalsh(hessian), 5) + 0.0}, "
          f"H @ ones = {np.abs(hessian @ np.ones(4)).max():.1e}")
