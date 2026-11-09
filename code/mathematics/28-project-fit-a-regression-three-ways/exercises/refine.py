"""Exercise 8: improve the normal-equations answer by solving again for the correction."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s01_fitters import digits  # noqa: E402
from s04_nist import load  # noqa: E402

for name in ("Longley", "Filip"):
    certified, y, p = load(name)
    x = np.column_stack([np.ones(len(y)), p]) if name == "Longley" else np.vander(p[:, 0], 11, increasing=True)
    gram = x.T @ x
    b = np.linalg.solve(gram, x.T @ y)
    steps = [digits(b, certified)]
    for _ in range(5):
        b = b + np.linalg.solve(gram, x.T @ (y - x @ b))   # the correction, from the current residual
        steps.append(digits(b, certified))
    print(f"{name:>8}: digits after 0..5 corrections", " ".join(f"{d:.2f}" for d in steps))
    r = np.linalg.qr(x, mode="r")
    b = np.linalg.solve(r.T @ r, x.T @ y)                   # R from QR in place of X^T X
    for _ in range(1):
        b = b + np.linalg.solve(r.T @ r, x.T @ (y - x @ b))
    print(f"{'':>8}  R^T R in place of X^T X, one correction: {digits(b, certified):.2f}")
