"""Exercise 1: the training-set size at which logistic regression first beats the hand-built
prototypes, over five seeded splits; the prototypes are re-chosen from each split's pool."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

X, y = load_digits(return_X_y=True)
sizes = np.unique(np.geomspace(10, 400, 20).astype(int))
for seed in range(5):
    order = np.random.default_rng(seed).permutation(len(y))
    test, pool = order[:797], order[797:]
    P = X[[pool[np.argmax(y[pool] == k)] for k in range(10)]]
    hand = (np.argmin(((X[test][:, None] - P[None]) ** 2).sum(2), 1) == y[test]).mean()
    first = next(n for n in sizes
                 if LogisticRegression(max_iter=5000).fit(X[pool[:n]], y[pool[:n]]).score(X[test], y[test]) > hand)
    print(f"split {seed}: prototypes {hand:.1%}; statistics ahead from n = {first}")
