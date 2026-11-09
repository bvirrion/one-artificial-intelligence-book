import numpy as np
from s07_kfold import kfold


def noise_table(seed=0, n=100, columns=200):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, columns)), rng.integers(0, 2, n)


def centroid_accuracy(X, y, train, test):
    """A small learner: predict the class whose training mean is nearer."""
    a, b = X[train][y[train] == 0].mean(axis=0), X[train][y[train] == 1].mean(axis=0)
    return np.mean(((X[test] - (a + b) / 2) @ (b - a) > 0) == y[test])


def cv_score(X, y, subset, folds):
    return float(np.mean([centroid_accuracy(X[:, subset], y, a, b) for a, b in folds]))


def best_on(X, y, subsets, folds):
    scores = [cv_score(X, y, s, folds) for s in subsets]
    best = int(np.argmax(scores))
    return subsets[best], scores[best]


if __name__ == "__main__":
    X, y = noise_table()
    rng = np.random.default_rng(1)
    subsets = [rng.choice(200, 5, replace=False) for _ in range(100)]
    _, score = best_on(X, y, subsets, list(kfold(len(y), 5)))
    print(f"labels are coin flips; best of 100 feature subsets, by 5-fold accuracy: {score:.3f}")
