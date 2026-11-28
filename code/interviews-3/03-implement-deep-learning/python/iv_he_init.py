import numpy as np


def he_init(sizes, rng, gain=2.0):
    """Weights N(0, gain / fan_in) and zero biases, layer by layer."""
    return [
        (rng.normal(0.0, np.sqrt(gain / m), size=(m, n)), np.zeros(n))
        for m, n in zip(sizes[:-1], sizes[1:], strict=True)
    ]


def mean_squares(x, layers):
    """Mean square of the activations after each ReLU layer."""
    out = []
    for W, b in layers:
        x = np.maximum(x @ W + b, 0.0)
        out.append(float((x * x).mean()))
    return out
