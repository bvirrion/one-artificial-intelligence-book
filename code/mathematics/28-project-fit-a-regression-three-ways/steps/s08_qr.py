"""Stage 5: rescue. First a smaller cut, then QR: by hand (Gram-Schmidt), then NumPy's."""
import numpy as np
from s01_fitters import digits
from s04_nist import load
from scipy.linalg import solve_triangular

certified, y, predictors = load("Filip")
x = np.vander(predictors[:, 0], 11, increasing=True)
b, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-20)
print(f"lstsq, rcond 1e-20: rank {rank}, digits {digits(b, certified):.2f}")


def gram_schmidt(a):
    """Q has orthonormal columns spanning those of a; R is upper triangular; a = Q R."""
    q, r = np.zeros(a.shape), np.zeros((a.shape[1], a.shape[1]))
    for j in range(a.shape[1]):
        r[:j, j] = q[:, :j].T @ a[:, j]               # components along the earlier directions
        v = a[:, j] - q[:, :j] @ r[:j, j]             # what is left is new
        r[j, j] = np.linalg.norm(v)
        q[:, j] = v / r[j, j]
    return q, r


for name, (q, r) in (("Gram-Schmidt", gram_schmidt(x)), ("np.linalg.qr", np.linalg.qr(x))):
    b = solve_triangular(r, q.T @ y)                  # R b = Q^T y, by back substitution
    loss = np.abs(q.T @ q - np.eye(11)).max()
    print(f"{name:>12}: largest entry of Q^T Q - I {loss:.1e}, digits {digits(b, certified):.2f}")
