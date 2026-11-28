import numpy as np


def perplexity(nll, mask):
    """exp of the mean negative log-likelihood over the real tokens of a batch.
    nll, mask: (B, T); mask is 1 on real tokens and 0 on padding."""
    mask = np.asarray(mask, dtype=float)
    return float(np.exp((nll * mask).sum() / mask.sum()))
