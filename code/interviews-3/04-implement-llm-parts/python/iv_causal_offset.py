import numpy as np


def causal_mask(T, S):
    """Mask (T, S), True where a query may attend, for T new queries placed after
    S - T cached keys: query i sits at position S - T + i and sees the keys
    up to that position."""
    if T > S:
        raise ValueError("more queries than keys")
    return np.tril(np.ones((T, S), dtype=bool), k=S - T)
