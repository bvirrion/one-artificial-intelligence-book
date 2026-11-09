import numpy as np
from s01_prior import rbf

if __name__ == "__main__":
    x = np.linspace(0, 10, 200)
    K = rbf(x, x)
    for jitter in (0.0, 1e-15, 1e-13, 1e-10, 1e-8, 1e-6):
        try:
            L = np.linalg.cholesky(K + jitter * np.eye(len(x)))  # a tiny variance on the diagonal: "jitter"
            print(f"jitter {jitter:.0e}: factored; L L^T is K to {np.abs(L @ L.T - K).max():.1e};"
                  f" the jitter adds noise of sd {np.sqrt(jitter):.0e} to each value")
        except np.linalg.LinAlgError:
            print(f"jitter {jitter:.0e}: not positive definite")
