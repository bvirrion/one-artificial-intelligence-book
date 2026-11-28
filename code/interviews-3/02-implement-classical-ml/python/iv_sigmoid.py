import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))  # in (0, 1]: it can underflow to 0, never overflow
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))
