import numpy as np


def cosine_matrix(A):
    """Cosine similarity between every pair of rows of A (n, d)."""
    U = A / np.linalg.norm(A, axis=1, keepdims=True)  # each row to unit length
    return U @ U.T
