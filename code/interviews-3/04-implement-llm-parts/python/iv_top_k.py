import numpy as np


def top_k_filter(logits, k):
    """Set every logit below the k-th largest of its row to -inf. Ties with the
    k-th value are kept, so a row may keep more than k tokens."""
    k = min(k, logits.shape[-1])
    kth = np.partition(logits, -k, axis=-1)[..., [-k]]  # no full sort
    return np.where(logits >= kth, logits, -np.inf)
