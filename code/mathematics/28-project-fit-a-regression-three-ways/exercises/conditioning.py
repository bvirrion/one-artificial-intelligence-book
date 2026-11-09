"""Exercise 1: the condition number of X, squared, against that of X^T X."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s04_nist import load  # noqa: E402

rng = np.random.default_rng(3)
problems = {"easy": np.column_stack([np.ones(1_000), rng.normal(size=(1_000, 4))])}
_, _, p = load("Longley")
problems["Longley"] = np.column_stack([np.ones(16), p])
_, _, p = load("Filip")
problems["Filip"] = np.vander(p[:, 0], 11, increasing=True)
for name, x in problems.items():
    s = np.linalg.svd(x, compute_uv=False)
    e = np.linalg.eigvalsh(x.T @ x)
    print(f"{name:>8}: cond(X)^2 {np.linalg.cond(x) ** 2:.3e}   cond(X^T X) {np.linalg.cond(x.T @ x):.3e}   "
          f"s_max^2 {s[0] ** 2:.6e}  largest eigenvalue {e[-1]:.6e}   smallest eigenvalue {e[0]:.3e}")
for name, x in problems.items():
    try:
        np.linalg.cholesky(x.T @ x)
        print(f"{name:>8}: Cholesky factor of the computed X^T X found")
    except np.linalg.LinAlgError as error:
        print(f"{name:>8}: Cholesky fails: {error}")
