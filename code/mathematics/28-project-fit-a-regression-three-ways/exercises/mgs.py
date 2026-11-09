"""Exercise 2: modified Gram-Schmidt, which subtracts each direction from the current remainder."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s01_fitters import digits  # noqa: E402
from s04_nist import load  # noqa: E402
from scipy.linalg import solve_triangular  # noqa: E402


def classical(a):
    q, r = np.zeros(a.shape), np.zeros((a.shape[1], a.shape[1]))
    for j in range(a.shape[1]):
        r[:j, j] = q[:, :j].T @ a[:, j]
        v = a[:, j] - q[:, :j] @ r[:j, j]
        r[j, j] = np.linalg.norm(v)
        q[:, j] = v / r[j, j]
    return q, r


def modified(a):
    q, r = a.astype(float).copy(), np.zeros((a.shape[1], a.shape[1]))
    for j in range(a.shape[1]):
        r[j, j] = np.linalg.norm(q[:, j])
        q[:, j] /= r[j, j]
        for k in range(j + 1, a.shape[1]):              # remove direction j from every later column now
            r[j, k] = q[:, j] @ q[:, k]
            q[:, k] -= r[j, k] * q[:, j]
    return q, r


certified, y, p = load("Filip")
x = np.vander(p[:, 0], 11, increasing=True)
for name, f in (("classical", classical), ("modified", modified), ("householder", np.linalg.qr)):
    q, r = f(x)
    print(f"{name:>12}: largest entry of Q^T Q - I {np.abs(q.T @ q - np.eye(11)).max():.1e}, "
          f"digits {digits(solve_triangular(r, q.T @ y), certified):.2f}")
