import numpy as np


def assign(X, C):
    """Nearest centre of each row of X, and the squared distance to it."""
    # |x - c|^2 = |x|^2 - 2 x.c + |c|^2 gives an (n, k) array, never (n, k, d)
    d2 = (X * X).sum(1)[:, None] - 2.0 * X @ C.T + (C * C).sum(1)
    np.maximum(d2, 0.0, out=d2)  # rounding can make a tiny distance negative
    labels = d2.argmin(1)
    return labels, d2[np.arange(len(X)), labels]
