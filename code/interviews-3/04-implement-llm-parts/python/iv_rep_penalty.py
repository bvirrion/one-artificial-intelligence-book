import numpy as np


def penalise_repeats(logits, ids, penalty):
    """Make every token already in a row's ids less likely, once however often it
    appeared: a positive logit is divided by penalty, a negative one multiplied."""
    out = logits.copy()
    for row, seen in enumerate(ids):
        u = np.unique(seen)
        z = out[row, u]
        out[row, u] = np.where(z > 0, z / penalty, z * penalty)
    return out
