"""Sample any Gaussian: start from standard normals and multiply by a Cholesky factor."""
import numpy as np

S = np.array([[2.0, 1.2], [1.2, 1.0]])
mu = np.array([1.0, -1.0])
L = np.linalg.cholesky(S)
print("L:")
print(L.round(4))
print("L L^T - S, largest entry:", np.abs(L @ L.T - S).max())
rng = np.random.default_rng(7)
z = rng.normal(size=(1_000_000, 2))
x = mu + z @ L.T
print("mean:", x.mean(axis=0).round(4))
print("sample covariance:")
print(np.cov(x.T).round(4))
library = rng.multivariate_normal(mu, S, size=1_000_000)
print("the library's sampler:")
print(np.cov(library.T).round(4))
