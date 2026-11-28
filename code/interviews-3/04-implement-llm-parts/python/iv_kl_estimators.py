import numpy as np


def kl_estimates(logp, logq):
    """Per-token estimates of KL(p || q) from tokens sampled from p, given their
    log-probabilities under p (the policy) and q (the reference)."""
    r = logq - logp  # log of the ratio q/p at the sampled token
    k1 = -r  # unbiased, but negative whenever q > p at the sample
    k3 = np.expm1(r) - r  # unbiased too, and never negative: e^r - 1 - r >= 0
    return k1, k3
