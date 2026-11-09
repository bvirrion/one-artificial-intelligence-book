"""The eigenvectors of a covariance are the axes of the cloud, and its eigenvalues the spreads along them."""
import numpy as np

S = np.array([[2.0, 1.2], [1.2, 1.0]])
values, vectors = np.linalg.eigh(S)
print("eigenvalues:", values.round(4))
print("eigenvectors, by column:")
print(vectors.round(4))
rng = np.random.default_rng(6)
x = rng.multivariate_normal([0, 0], S, size=1_000_000)
along = x @ vectors
print("sample covariance in the eigenvector axes:")
print(np.cov(along.T).round(4))
