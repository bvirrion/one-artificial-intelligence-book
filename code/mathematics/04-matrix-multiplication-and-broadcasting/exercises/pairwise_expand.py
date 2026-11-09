"""Exercise 7: pairwise distances from the dot products, with no third axis."""
import numpy as np


def by_axis(X):
    gap = X[:, None, :] - X[None, :, :]
    return np.sqrt((gap ** 2).sum(axis=-1))


def by_expansion(X):
    squares = (X ** 2).sum(axis=1)
    d2 = squares[:, None] - 2 * X @ X.T + squares[None, :]
    with np.errstate(invalid="ignore"):
        return np.sqrt(d2)


rng = np.random.default_rng(0)
X = rng.normal(size=(800, 16))
gap = by_axis(X) - by_expansion(X)
nans = int(np.isnan(gap).sum())
print("nan entries on random data:", nans, "all on the diagonal:", bool(np.isnan(np.diag(gap)).sum() == nans))
print("largest difference elsewhere:", np.nanmax(np.abs(gap)))
n, d = X.shape
print(f"memory of the gap array: {n * n * d * 8 / 1e6:.1f} MB; of X @ X.T: {n * n * 8 / 1e6:.1f} MB")
print(f"at n = 20000, d = 16: {20000 ** 2 * 16 * 8 / 1e9:.1f} GB and {20000 ** 2 * 8 / 1e9:.1f} GB")

Y = rng.normal(size=(50, 16)) * 1e3
Y[10] = Y[3]
D = by_expansion(Y)
print("nan entries with a duplicated point:", int(np.isnan(D).sum()))
print("distance from point 3 to its copy:", D[3, 10])
print("diagonal entries that are nan:", int(np.isnan(np.diag(D)).sum()))
squares = (Y ** 2).sum(axis=1)
d2 = squares[:, None] - 2 * Y @ Y.T + squares[None, :]
print("most negative squared distance:", d2.min())
print("with the guard, nans:", int(np.isnan(np.sqrt(np.maximum(d2, 0.0))).sum()))
