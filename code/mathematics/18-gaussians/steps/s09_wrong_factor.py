"""Use the covariance where its Cholesky factor belongs."""
import numpy as np

S = np.array([[2.0, 1.2], [1.2, 1.0]])
rng = np.random.default_rng(8)
z = rng.normal(size=(1_000_000, 2))
x = z @ S.T
print("the sample covariance we get:")
print(np.cov(x.T).round(3))
print("S @ S:")
print((S @ S).round(3))
print("the covariance we asked for:")
print(S)
got = np.linalg.eigh(np.cov(x.T))[1]
want = np.linalg.eigh(S)[1]
print("the axes of the cloud against the ones we wanted, dot products:", np.abs(got.T @ want).diagonal().round(4))
