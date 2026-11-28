import numpy as np


def standardise(X):
    """Columns to mean 0 and standard deviation 1."""
    sd = X.std(0)
    return (X - X.mean(0)) / np.where(sd > 0, sd, 1.0)  # a constant column stays 0
