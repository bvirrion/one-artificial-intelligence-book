import numpy as np


def pca(X, k):
    """Top k principal directions (rows), their variances and variance shares."""
    mean = X.mean(0)
    _, s, Vt = np.linalg.svd(X - mean, full_matrices=False)
    # an SVD's signs are arbitrary: make each direction's largest entry positive
    Vt *= np.sign(Vt[np.arange(len(Vt)), np.abs(Vt).argmax(1)])[:, None]
    var = s**2 / (len(X) - 1)
    return mean, Vt[:k], var[:k], var[:k] / var.sum()


def pca_transform(X, mean, components):
    return (X - mean) @ components.T
