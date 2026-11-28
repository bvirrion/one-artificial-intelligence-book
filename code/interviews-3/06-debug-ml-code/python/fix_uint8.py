import numpy as np


def frame_change(a, b):
    """Mean absolute pixel change between two uint8 frames."""
    return np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()  # no wrap-around
