import numpy as np


def cross_entropy(logits, target, ignore_index=-100):
    """Mean cross-entropy over the rows whose target is not ignore_index, and
    its gradient in the logits (zero on ignored rows)."""
    keep = target != ignore_index
    n = int(keep.sum())
    z = logits - logits.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    grad = np.zeros_like(logits)
    if n == 0:
        return np.nan, grad  # a mean over no rows: as PyTorch, NaN
    rows = np.flatnonzero(keep)
    loss = -logp[rows, target[rows]].mean()
    grad[rows] = np.exp(logp[rows])
    grad[rows, target[rows]] -= 1.0
    return loss, grad / n  # divided by the kept rows, not by all rows
