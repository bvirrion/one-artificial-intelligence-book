import numpy as np


def softmax(logits):
    """Class probabilities for a batch of logits (B, C)."""
    z = logits - logits.max()
    e = np.exp(z)
    return e / e.sum(axis=0, keepdims=True)
