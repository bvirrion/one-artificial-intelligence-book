import numpy as np


def bnb_fit(X, y, alpha=1.0):
    """P(word present | class), smoothed: (docs with it + a) / (docs + 2a)."""
    B = (X > 0).astype(float)
    classes = np.unique(y)
    n_c = np.array([(y == c).sum() for c in classes])
    with_w = np.stack([B[y == c].sum(0) for c in classes])
    p = (with_w + alpha) / (n_c[:, None] + 2 * alpha)
    return classes, np.log(n_c / len(y)), np.log(p), np.log1p(-p)


def bnb_log_joint(X, log_prior, log_p, log_not_p):
    B = (X > 0).astype(float)
    return log_prior + B @ log_p.T + (1 - B) @ log_not_p.T  # absent words count
