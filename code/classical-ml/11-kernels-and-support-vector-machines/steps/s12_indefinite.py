import numpy as np
from s05_smo_core import smo
from s10_rings import decision, rings


def similarity(A, B):
    """Looks like a kernel: large when the rows look alike. Not a kernel."""
    return -np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)) ** 3 + np.tanh(3 * A @ B.T - 1)


X, y, Xt, yt = rings()
K = similarity(X, X)
eigenvalues = np.linalg.eigvalsh(K)
print(f"Gram matrix: smallest eigenvalue {eigenvalues[0]:.1f}, largest {eigenvalues[-1]:.1f}, "
      f"negative {int((eigenvalues < -1e-9).sum())} of {len(y)}")
curve = np.diag(K)[:, None] + np.diag(K)[None, :] - 2 * K
print(f"pairs with curvature at or below zero {np.mean(curve[~np.eye(len(y), dtype=bool)] <= 1e-12):.3f}")
limit = 200
alpha, b, sweeps = smo(K, y, C=1.0, sweeps=limit)
print(f"sweeps {sweeps} (limit {limit}), support vectors {int((alpha > 1e-6).sum())}")
print(f"train {np.mean(np.sign(decision(alpha, b, y, K)) == y):.3f}", end="  ")
print(f"test {np.mean(np.sign(decision(alpha, b, y, similarity(Xt, X))) == yt):.3f}")
