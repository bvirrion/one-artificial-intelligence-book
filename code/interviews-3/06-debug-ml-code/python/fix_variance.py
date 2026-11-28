import numpy as np


def variance(x):
    """Population variance of float32 data in one pass."""
    x = x.astype(np.float32)
    shift = x[0]  # any value near the data: the subtraction is then exact enough
    d = x - shift
    return float((d * d).mean() - d.mean() ** 2)
