import numpy as np


def weighted_stump(X, y, w):
    """Stump h(x) = s if x_f > t else -s, least weighted error; y in {-1, +1}."""
    best = (np.inf, 0, 0.0, 1)
    for f in range(X.shape[1]):
        o = np.argsort(X[:, f], kind="stable")
        xs, ys, ws = X[o, f], y[o], w[o]
        pos = np.concatenate([[0.0], np.cumsum(ws * (ys > 0))])  # + weight left of i
        neg = np.concatenate([[0.0], np.cumsum(ws * (ys < 0))])
        err = pos + (neg[-1] - neg)  # s = +1: left says -1, right says +1
        ok = np.ones(len(xs) + 1, dtype=bool)
        ok[1:-1] = xs[1:] > xs[:-1]
        cuts = np.concatenate([[-np.inf], (xs[1:] + xs[:-1]) / 2, [np.inf]])
        for s, e in ((1, err), (-1, w.sum() - err)):
            i = int(np.where(ok, e, np.inf).argmin())
            if e[i] < best[0]:
                best = (e[i], f, cuts[i], s)
    return best


def adaboost(X, y, rounds):
    w = np.full(len(y), 1.0 / len(y))
    model = []
    for _ in range(rounds):
        err, f, t, s = weighted_stump(X, y, w)
        if err <= 1e-12:  # a perfect stump: alone it is the answer
            return [(1.0, f, t, s)]
        a = 0.5 * np.log((1 - err) / err)
        h = np.where(X[:, f] > t, s, -s)
        w = w * np.exp(-a * y * h)  # mistakes grow by e^a, hits shrink by e^-a
        w /= w.sum()
        model.append((a, f, t, s))
    return model


def adaboost_predict(X, model):
    score = sum(a * np.where(X[:, f] > t, s, -s) for a, f, t, s in model)
    return np.where(score >= 0, 1, -1)
