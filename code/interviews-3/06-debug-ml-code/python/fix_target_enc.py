import numpy as np


def target_encode(category, y, prior=0.5, strength=1.0):
    """Replace each category by the mean label of its other rows, as a feature."""
    sums = np.bincount(category, weights=y)
    counts = np.bincount(category)
    others = sums[category] - y  # leave the row's own label out
    return (others + strength * prior) / (counts[category] - 1 + strength)
