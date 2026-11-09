"""Any B with B B^T = S samples the same Gaussian; a singular S has no Cholesky factor but still has one of these."""
import numpy as np

S = np.array([[2.0, 1.2], [1.2, 1.0]])


def eig_factor(S):
    values, vectors = np.linalg.eigh(S)
    return vectors * np.sqrt(np.clip(values, 0, None))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    L = np.linalg.cholesky(S)
    B = eig_factor(S)
    print("B B^T - S, largest:", np.abs(B @ B.T - S).max().round(14))
    Q = np.linalg.solve(L, B)
    print("L^-1 B is orthogonal:", np.allclose(Q @ Q.T, np.eye(2)))
    z = rng.normal(size=(1_000_000, 2))
    print("sample covariance with L:", np.cov((z @ L.T).T).round(3).tolist())
    print("sample covariance with B:", np.cov((z @ B.T).T).round(3).tolist())
    singular = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
    C = eig_factor(singular)
    x = z[:, 0:1] @ C[:, [-1]].T + rng.normal(size=(1_000_000, 1)) @ C[:, [-2]].T
    print("the singular one, by eigenvectors:", np.cov(x.T).round(2).tolist())
    print("x0 - x1 is exactly 0, up to rounding:", np.abs(x[:, 0] - x[:, 1]).max().round(12))
