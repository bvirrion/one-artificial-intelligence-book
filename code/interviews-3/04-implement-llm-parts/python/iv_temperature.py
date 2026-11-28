import numpy as np


def sample(logits, temperature, rng):
    """One token per row of logits (B, V). Temperature 0 is greedy and draws nothing."""
    if temperature == 0:
        return logits.argmax(-1)
    z = logits / temperature
    p = np.exp(z - z.max(-1, keepdims=True))
    cdf = np.cumsum(p, -1)
    u = rng.random((len(z), 1)) * cdf[:, -1:]  # scale u instead of normalising p
    return np.minimum((cdf <= u).sum(-1), z.shape[-1] - 1)  # first index with cdf > u
