import numpy as np


def clip_grad_norm(grads, max_norm, eps=1e-6):
    """Scale every gradient by one factor so that their joint L2 norm is at most
    max_norm. In place; returns the norm before clipping."""
    total = float(np.sqrt(sum((g * g).sum() for g in grads)))
    coef = max_norm / (total + eps)
    if coef < 1.0:
        for g in grads:
            g *= coef
    return total
