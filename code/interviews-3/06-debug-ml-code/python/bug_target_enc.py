import numpy as np


def target_encode(category, y):
    """Replace each category by the mean label of its rows, as a feature."""
    sums = np.bincount(category, weights=y)
    counts = np.bincount(category)
    return sums[category] / counts[category]
