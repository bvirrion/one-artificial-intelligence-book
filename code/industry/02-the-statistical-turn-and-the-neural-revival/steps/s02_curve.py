"""Chart data for the turn: both systems at 12 training-set sizes from 10 to 1,000, and the
smallest size at which the statistics beat the hand-built system. Same split as step 1."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

X, y = load_digits(return_X_y=True)
order = np.random.default_rng(0).permutation(len(y))
test, pool = order[:797], order[797:]


def prototypes():
    """The hand-built system: the first example of each digit in the pool, chosen once."""
    return X[[pool[np.argmax(y[pool] == k)] for k in range(10)]]


def nearest(P, images):
    return np.argmin(((images[:, None] - P[None]) ** 2).sum(2), axis=1)


def statistical(n):
    model = LogisticRegression(max_iter=5000).fit(X[pool[:n]], y[pool[:n]])
    return model.score(X[test], y[test])


hand = (nearest(prototypes(), X[test]) == y[test]).mean()
sizes = np.unique(np.geomspace(10, 1000, 12).astype(int))
curve = [statistical(n) for n in sizes]
print("n    " + " ".join(f"{n:5d}" for n in sizes))
print("stat " + " ".join(f"{a:5.1%}" for a in curve))
print(f"hand {hand:5.1%} at every n")
first = next(n for n, a in zip(sizes, curve, strict=True) if a > hand)
print(f"statistics first ahead at n = {first}")
