"""A linear map of a Gaussian: the covariance goes to A S A^T, and a projection has variance a^T S a."""
import numpy as np

mu = np.array([1.0, -1.0, 2.0])
S = np.array([[2.0, 1.2, 0.5], [1.2, 1.0, 0.3], [0.5, 0.3, 1.5]])
A = np.array([[1.0, 1.0, 0.0], [0.0, 2.0, -1.0]])
a = np.array([1.0, -2.0, 1.0])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.multivariate_normal(mu, S, size=1_000_000)
    print("A mu:", A @ mu, " sample:", (x @ A.T).mean(axis=0).round(3))
    print("A S A^T:")
    print((A @ S @ A.T).round(3))
    print("sample:")
    print(np.cov((x @ A.T).T).round(3))
    print(f"a^T S a = {a @ S @ a:.3f}  sample {(x @ a).var():.3f}")
