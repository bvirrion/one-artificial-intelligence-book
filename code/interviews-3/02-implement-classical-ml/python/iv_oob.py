import numpy as np


def oob_accuracy(X, y, fit, predict, n_models, rng):
    """Bagging's out-of-bag accuracy: each row is scored only by the models
    whose bootstrap sample left it out. Also returns the share of rows scored."""
    n, n_classes = len(y), int(y.max()) + 1
    votes = np.zeros((n, n_classes))
    for _ in range(n_models):
        idx = rng.integers(0, n, size=n)
        oob = np.ones(n, dtype=bool)
        oob[idx] = False
        model = fit(X[idx], y[idx])
        votes[np.flatnonzero(oob), predict(model, X[oob])] += 1
    scored = votes.sum(1) > 0  # a row drawn by every bag has no vote
    return (votes[scored].argmax(1) == y[scored]).mean(), scored.mean()
