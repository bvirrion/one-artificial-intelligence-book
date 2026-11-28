import numpy as np


def cosine_matrix(A):
    """Cosine similarity between every pair of rows of A (n, d)."""
    U = A / np.linalg.norm(A, axis=0)
    return U @ U.T
