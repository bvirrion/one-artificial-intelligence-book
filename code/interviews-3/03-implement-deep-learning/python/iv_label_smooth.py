import numpy as np


def smoothed_ce(logits, target, eps):
    """Cross-entropy against (1 - eps) one-hot + eps / C, from logits; the
    gradient in the logits is softmax minus that target, over n."""
    n, C = logits.shape
    z = logits - logits.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    q = np.full((n, C), eps / C)
    q[np.arange(n), target] += 1.0 - eps
    return -(q * logp).sum(1).mean(), (np.exp(logp) - q) / n
