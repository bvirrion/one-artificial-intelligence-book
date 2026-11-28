import numpy as np


def softmax(logits):
    """Class probabilities for a batch of logits (B, C)."""
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)  # over classes, per row
