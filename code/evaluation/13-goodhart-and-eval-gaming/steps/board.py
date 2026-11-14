"""Ch. 13's leaderboard: a task with a weak signal in 8 of 200 features, a training set, a
public test set and a fresh one. Teams tune a shared baseline, one change per submission,
and keep a change when the test set scores it at least as well."""
import math

import numpy as np

D, SIGNAL, WEIGHT = 200, 8, 0.25
BASELINE = list(range(6)) + list(range(100, 114))   # six signal features and fourteen others


def world(seed=0, n_test=500, n_train=1000, n_fresh=500):
    rng = np.random.default_rng(seed)
    w = np.zeros(D)
    w[:SIGNAL] = WEIGHT

    def draw(n):
        x = rng.standard_normal((n, D))
        return x, x @ w + rng.standard_normal(n) > 0
    return {"w": w, "train": draw(n_train), "test": draw(n_test), "fresh": draw(n_fresh)}


def fit(data, features):
    """A submission's model: each chosen feature weighted by its correlation with y."""
    x, y = data["train"]
    c = np.zeros(D)
    c[features] = x[:, features].T @ (2.0 * y - 1) / len(y)
    return c


def score(data, c, part):
    x, y = data[part]
    return float(((x @ c > 0) == y).mean())


def true_score(data, c):
    """Accuracy on the whole population, exact: x is Gaussian, so one angle decides it."""
    w = data["w"]
    return 0.5 + math.asin(c @ w / (np.linalg.norm(c) * math.sqrt(w @ w + 1))) / math.pi


def tweak(features, rng):
    """One change: drop a feature, or add one."""
    f = list(features)
    if rng.random() < 0.5 and len(f) > 1:
        f.pop(int(rng.integers(len(f))))
    elif (new := int(rng.integers(D))) not in f:
        f.append(new)
    return f


def compete(data, teams=20, rounds=50, judge=None, seed=1):
    """Each team submits once a round; for every team and round, the kept model's scores:
    (as judged, test, fresh, true). The judge is the test set unless one is given."""
    rng = np.random.default_rng(seed)
    judge = judge or (lambda c: score(data, c, "test"))
    board = []
    for _ in range(teams):
        kept, history = BASELINE, []
        c = fit(data, kept)
        best = judge(c)
        for r in range(rounds):
            if r:
                f = tweak(kept, rng)
                if (s := judge(cf := fit(data, f))) >= best:
                    kept, c, best = f, cf, s
            history.append((best, score(data, c, "test"), score(data, c, "fresh"),
                            true_score(data, c)))
        board.append(history)
    return board


def leader(board, r):
    """The top of the leaderboard after r rounds: the team whose kept model is judged best."""
    return max((h[r - 1] for h in board), key=lambda row: row[0])
