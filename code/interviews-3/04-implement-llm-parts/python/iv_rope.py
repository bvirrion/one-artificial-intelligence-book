import numpy as np


def rope(x, positions, base=10000.0):
    """Rotary positions on (..., T, d), d even, in the half-split layout: feature i
    pairs with feature i + d/2, and the pair at position m turns by m * base^(-2i/d)."""
    d = x.shape[-1]
    freq = base ** (-np.arange(d // 2) * 2.0 / d)  # (d/2,)
    angle = np.asarray(positions)[:, None] * freq  # (T, d/2)
    cos, sin = np.cos(angle), np.sin(angle)
    a, b = x[..., : d // 2], x[..., d // 2 :]
    return np.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)
