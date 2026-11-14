"""The statistical turn on a stand-in: a hand-built classifier whose knowledge is fixed when
it is written (one chosen example per digit as its prototype), against logistic regression
trained on more and more examples. scikit-learn's bundled digits; the split is seeded."""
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
print(f"hand-built, 10 prototypes: {hand:.1%} right on {len(test)} test images, for any n")
for n in (10, 20, 50, 100, 200, 500, 1000):
    print(f"logistic regression on {n:4} examples: {statistical(n):.1%}")
