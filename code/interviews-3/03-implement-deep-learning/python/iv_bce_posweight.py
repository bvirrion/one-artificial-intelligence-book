import numpy as np


def softplus(t):
    return np.logaddexp(0.0, t)  # log(1 + e^t), stable for any t


def bce_pos_weight(z, y, pos_weight):
    """Mean of -[w y log sigma(z) + (1 - y) log(1 - sigma(z))] from logits,
    and its gradient in z."""
    loss = pos_weight * y * softplus(-z) + (1 - y) * softplus(z)
    sig = np.exp(-softplus(-z))  # sigma(z), without overflow
    grad = (pos_weight * y * (sig - 1) + (1 - y) * sig) / z.size
    return loss.mean(), grad
