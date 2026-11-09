"""The log density with a general covariance: solve with the factor, and don't invert."""
import numpy as np
from scipy.stats import multivariate_normal

rng = np.random.default_rng(10)
d = 1000
A = rng.normal(size=(d, d))
S = A @ A.T / d + 1e-4 * np.eye(d)
mu = np.zeros(d)
x = np.linalg.cholesky(S) @ rng.normal(size=d)


def log_density(x, mu, S):
    L = np.linalg.cholesky(S)
    y = np.linalg.solve(L, x - mu)
    return -0.5 * y @ y - np.log(np.diag(L)).sum() - 0.5 * len(x) * np.log(2 * np.pi)


print(f"by the factor: {log_density(x, mu, S):.6f}")
print(f"SciPy:         {multivariate_normal(mu, S).logpdf(x):.6f}")
print("np.linalg.det(S):", np.linalg.det(S))
print("twice the sum of the logs of L's diagonal:", (2 * np.log(np.diag(np.linalg.cholesky(S))).sum()).round(2))
inverse = np.linalg.inv(S)
direct = np.linalg.solve(S, x)
print(f"condition number: {np.linalg.cond(S):.2e}")
print(f"residual with inv:   {np.linalg.norm(S @ (inverse @ x) - x):.2e}")
print(f"residual with solve: {np.linalg.norm(S @ direct - x):.2e}")
