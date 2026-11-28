import numpy as np


def variance(x):
    """Population variance of float32 data in one pass."""
    x = x.astype(np.float32)
    return float((x * x).mean() - x.mean() ** 2)
