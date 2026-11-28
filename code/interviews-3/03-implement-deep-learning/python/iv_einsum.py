import numpy as np


def head_scores(q, k):
    """(batch, heads, query, d) and (batch, heads, key, d) -> (b, h, query, key)."""
    return np.einsum("bhqd,bhkd->bhqk", q, k) / np.sqrt(q.shape[-1])


def bilinear(x, A, y):
    """x_b^T A y_b for every row b."""
    return np.einsum("bi,ij,bj->b", x, A, y)


def diag_of_product(A, B):
    """The diagonal of A @ B in O(n^2), without forming the product."""
    return np.einsum("ij,ji->i", A, B)
