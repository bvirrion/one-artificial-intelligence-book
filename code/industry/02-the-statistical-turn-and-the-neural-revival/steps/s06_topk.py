"""Top-1 and top-k error measured on our own classifier: logistic regression on 1,000 digits,
scored on the 797 held-out ones of step 1. A guess counts if the label is among the k best."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

X, y = load_digits(return_X_y=True)
order = np.random.default_rng(0).permutation(len(y))
test, pool = order[:797], order[797:]
model = LogisticRegression(max_iter=5000).fit(X[pool[:1000]], y[pool[:1000]])
scores = model.predict_proba(X[test])


def top_k_error(scores, labels, k):
    """Share of examples whose label is not among the k highest-scoring classes."""
    best = np.argsort(-scores, axis=1)[:, :k]
    return 1 - (best == labels[:, None]).any(axis=1).mean()


for k in (1, 2, 3, 5):
    chance = 1 - k / scores.shape[1]
    err = top_k_error(scores, y[test], k)
    print(f"top-{k} error {err:6.2%}   a uniform guess: {chance:5.1%}")
