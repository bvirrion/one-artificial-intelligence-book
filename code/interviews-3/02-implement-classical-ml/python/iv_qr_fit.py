import numpy as np
from scipy.linalg import solve_triangular


def fit_qr(A, y, rtol=1e-10):
    """Least squares through A = QR: solve R x = Q^T y, never A^T A."""
    Q, R = np.linalg.qr(A)  # reduced: Q is n x d with orthonormal columns
    diag = np.abs(np.diag(R))
    if diag.min() <= rtol * diag.max():
        raise np.linalg.LinAlgError("columns of A are (nearly) dependent")
    return solve_triangular(R, Q.T @ y)  # back substitution, O(d^2)
