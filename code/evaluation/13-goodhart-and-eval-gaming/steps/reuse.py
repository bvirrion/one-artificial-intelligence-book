"""Ch. 13's reusable holdout: Dwork and colleagues' experiment, smaller. Labels are coin
flips, so no classifier beats 50% on new data; an analyst picks the variables most correlated
with the label on the training set, keeps those the holdout confirms, and votes with them."""
import numpy as np


def datasets(seed, n=4000, d=4000):
    """Training, holdout and fresh sets: n rows of d Gaussian variables, labels -1 or 1."""
    rng = np.random.default_rng(seed)
    return [(rng.standard_normal((n, d), dtype=np.float32),
             rng.choice(np.float32([-1, 1]), n)) for _ in range(3)]


def thresholdout(train, holdout, rng, threshold=0.04, noise=0.01):
    """The training value where the holdout agrees with it within a noisy threshold; else
    the holdout value plus noise (Gaussian noise, as in the paper's experiment)."""
    train, holdout = np.asarray(train), np.asarray(holdout)
    differ = np.abs(train - holdout) > threshold + rng.normal(0, noise, train.shape)
    return np.where(differ, holdout + rng.normal(0, noise, train.shape), train)


def analyst(sets, ks, reuse, seed=0):
    """For each k: accuracy on training, the accuracy the holdout reports, and on fresh."""
    (xt, yt), (xh, yh), (xf, yf) = sets
    rng, n = np.random.default_rng(seed), len(yt)
    wt, wh = xt.T @ yt / n, xh.T @ yh / n          # each variable's correlation with y
    if reuse:
        wh = thresholdout(wt, wh, rng)
    t = 1 / np.sqrt(n)
    agree = np.flatnonzero((wt * wh > 0) & (np.abs(wt) >= t) & (np.abs(wh) >= t))
    order = agree[np.argsort(-np.abs(wt[agree]))]
    rows = []
    for k in ks:
        v = order[:k]
        acc = [float(np.mean(np.sign(x[:, v] @ np.sign(wt[v])) == y)) for x, y in sets]
        said = float(thresholdout([acc[0]], [acc[1]], rng)[0]) if reuse else acc[1]
        rows.append((acc[0], said, acc[2]))
    return rows
