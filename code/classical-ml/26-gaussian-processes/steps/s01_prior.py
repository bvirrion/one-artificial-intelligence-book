import numpy as np


def rbf(a, b, length=1.0, scale=1.0):
    """The RBF kernel written with a length-scale: scale^2 exp(-(a - b)^2 / (2 length^2))."""
    return scale**2 * np.exp(-np.subtract.outer(a, b) ** 2 / (2 * length**2))


def draw(K, count, seed=0):
    """Functions from N(0, K): L z with K = L L^T and z standard normal."""
    L = np.linalg.cholesky(K)
    return L @ np.random.default_rng(seed).normal(size=(len(K), count))


if __name__ == "__main__":
    x = np.linspace(0, 10, 25)
    K = rbf(x, x)
    print(f"{len(x)} inputs; Gram matrix {K.shape}, smallest eigenvalue {np.linalg.eigvalsh(K).min():.1e}")
    f = draw(K, 5)
    print("five functions at x = 0, 2.5, 5, 7.5, 10:")
    print(np.round(f[::6].T, 2))
    print(f"correlation of neighbours 0.42 apart {np.corrcoef(f[:-1].ravel(), f[1:].ravel())[0, 1]:.3f};"
          f" the kernel says {np.exp(-(10 / 24) ** 2 / 2):.3f}")
