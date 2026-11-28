import numpy as np


def scale(X_train, X_test):
    """Standardise both sets with one set of statistics."""
    both = np.vstack([X_train, X_test])
    mu, sd = both.mean(0), both.std(0)
    return (X_train - mu) / sd, (X_test - mu) / sd
