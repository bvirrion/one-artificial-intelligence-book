import numpy as np


def rms_norm(x, weight, eps=1e-6):
    """x / sqrt(mean(x^2) + eps) * weight over the last axis. No mean is
    subtracted and there is no bias, unlike layer normalisation."""
    ms = (x * x).mean(-1, keepdims=True)
    return x / np.sqrt(ms + eps) * weight
