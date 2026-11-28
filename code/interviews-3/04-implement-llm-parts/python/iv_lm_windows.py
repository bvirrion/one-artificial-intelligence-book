import numpy as np


def lm_windows(tokens, T, B, rng):
    """B random windows of a 1-D token array: inputs (B, T) and targets (B, T),
    the targets being the inputs shifted by one position."""
    tokens = np.asarray(tokens)
    if len(tokens) < T + 1:
        raise ValueError("need at least T + 1 tokens")
    starts = rng.integers(0, len(tokens) - T, size=B)  # high is exclusive
    idx = starts[:, None] + np.arange(T + 1)  # T + 1 consecutive positions
    window = tokens[idx]
    return window[:, :-1], window[:, 1:]
