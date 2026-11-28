import numpy as np


def bradley_terry(r_chosen, r_rejected):
    """Mean of -log sigma(r_c - r_r) over the pairs, and its gradients in the two
    rewards. Stable for any margin."""
    m = r_chosen - r_rejected
    loss = np.logaddexp(0.0, -m).mean()  # softplus(-m) = -log sigma(m)
    g = -np.exp(-np.logaddexp(0.0, m)) / m.size  # -sigma(-m) / n, without overflow
    return loss, g, -g
