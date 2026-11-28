import numpy as np


def sq_dists(X, Y):
    """Squared Euclidean distances between the rows of X (n x d) and Y (m x d),
    without a Python loop: |x|^2 + |y|^2 - 2 x.y, one matrix product. Rounding
    can make an entry slightly negative, so clamp at zero."""
    xx = np.einsum("ij,ij->i", X, X)[:, None]
    yy = np.einsum("ij,ij->i", Y, Y)[None, :]
    return np.maximum(xx + yy - 2.0 * (X @ Y.T), 0.0)


def dists(X, Y):
    return np.sqrt(sq_dists(X, Y))
