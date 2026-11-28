import numpy as np
from iv_sse_split import best_sse_split


def boost(X, y, rounds, lr):
    """Gradient boosting for squared loss with stumps. Each stump fits the
    residual y - F, the negative gradient of (y - F)^2 / 2."""
    f0 = y.mean()
    F = np.full(len(y), f0)
    stumps = []
    for _ in range(rounds):
        r = y - F
        split = best_sse_split(X, r)
        if split is None:  # the residuals are constant: nothing left to fit
            break
        f, t = split
        go = X[:, f] <= t
        stump = (f, t, r[go].mean(), r[~go].mean())  # leaf value: mean residual
        stumps.append(stump)
        F += lr * np.where(go, stump[2], stump[3])
    return f0, stumps


def boost_predict(X, f0, stumps, lr):
    F = np.full(len(X), f0)
    for f, t, lv, rv in stumps:
        F += lr * np.where(X[:, f] <= t, lv, rv)
    return F
