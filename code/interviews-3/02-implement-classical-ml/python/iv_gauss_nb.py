import numpy as np


def gnb_fit(X, y, var_smoothing=1e-9):
    classes = np.unique(y)
    mu = np.stack([X[y == c].mean(0) for c in classes])
    var = np.stack([X[y == c].var(0) for c in classes])
    var += var_smoothing * X.var(0).max()  # a constant feature in a class: no 1/0
    log_prior = np.log(np.array([(y == c).mean() for c in classes]))
    return classes, mu, var, log_prior


def gnb_log_proba(X, mu, var, log_prior):
    z2 = ((X[:, None, :] - mu) ** 2 / var).sum(2)  # (rows, classes)
    joint = log_prior - 0.5 * (np.log(2 * np.pi * var).sum(1) + z2)
    m = joint.max(1, keepdims=True)
    return joint - (m + np.log(np.exp(joint - m).sum(1, keepdims=True)))
