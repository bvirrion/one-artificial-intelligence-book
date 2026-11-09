import numpy as np
from s01_pca import pca
from sklearn.datasets import load_digits


def reconstruct(X, mean, Vt, k):
    """Project on the first k directions and map back to the 64 pixels."""
    Z = (X - mean) @ Vt[:k].T
    return mean + Z @ Vt[:k]


if __name__ == "__main__":
    X, y = load_digits(return_X_y=True)
    mean, S, Vt = pca(X)
    print(" k   squared error (sum)   sum of the discarded S**2   error per pixel")
    for k in (2, 10, 30):
        error = ((X - reconstruct(X, mean, Vt, k)) ** 2).sum()
        print(f"{k:2d} {error:20.1f} {(S[k:] ** 2).sum():26.1f} {np.sqrt(error / X.size):15.2f}")
