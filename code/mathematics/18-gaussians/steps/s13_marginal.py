"""A marginal of a Gaussian: drop the coordinates you don't want."""
import numpy as np

mu = np.array([1.0, -1.0, 2.0])
S = np.array([[2.0, 1.2, 0.5], [1.2, 1.0, 0.3], [0.5, 0.3, 1.5]])
rng = np.random.default_rng(11)
x = rng.multivariate_normal(mu, S, size=1_000_000)
print("coordinates 0 and 2, sample mean:", x[:, [0, 2]].mean(axis=0).round(3))
print("coordinates 0 and 2, sample covariance:")
print(np.cov(x[:, [0, 2]].T).round(3))
print("the same rows and columns of S:")
print(S[np.ix_([0, 2], [0, 2])])
z = (x[:, 0] - mu[0]) / np.sqrt(S[0, 0])
print(f"coordinate 0, standardised, within 1 and 2: {(np.abs(z) < 1).mean():.4f} {(np.abs(z) < 2).mean():.4f}")
