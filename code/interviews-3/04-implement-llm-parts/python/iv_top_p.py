import numpy as np


def top_p_filter(logits, p):
    """Keep, in each row, the most likely tokens whose probabilities add up to at
    least p: a token stays if the mass of the tokens above it is below p."""
    order = np.argsort(-logits, axis=-1, kind="stable")
    z = np.take_along_axis(logits, order, -1)
    probs = np.exp(z - z[..., :1])
    probs /= probs.sum(-1, keepdims=True)
    before = np.cumsum(probs, -1) - probs  # mass strictly above each token
    drop = np.zeros(logits.shape, dtype=bool)
    np.put_along_axis(drop, order, before >= p, -1)  # back to vocabulary order
    return np.where(drop, -np.inf, logits)
