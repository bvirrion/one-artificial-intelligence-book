import numpy as np


def nb_log_proba(X, log_prior, log_lik):
    """log P(class | document) for each row of the count matrix X."""
    joint = X @ log_lik.T + log_prior  # log P(c) + sum_w n_w log P(w | c)
    m = joint.max(1, keepdims=True)  # log-sum-exp, shifted to avoid underflow
    return joint - (m + np.log(np.exp(joint - m).sum(1, keepdims=True)))
