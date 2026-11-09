"""Exercise 8: the best tree of depth two, found by trying every root, against the greedy one."""
import numpy as np
from s02_split import best_split
from s03_grow import grow
from s04_predict import predict
from sklearn.datasets import load_breast_cancer
from xor import board


def errors(y, classes):
    return len(y) - max(np.sum(y == c) for c in classes)


def child_errors(X, y, classes):
    """Errors of the best single question under one root branch, chosen by Gini as the greedy tree would."""
    if errors(y, classes) == 0:
        return 0
    _, j, t = best_split(X, y, classes)
    if j is None:
        return errors(y, classes)
    go = X[:, j] <= t
    return errors(y[go], classes) + errors(y[~go], classes)


def exhaustive(X, y, candidates=None):
    classes = np.unique(y)
    best = len(y)
    for j in range(X.shape[1]):
        values = np.unique(X[:, j])
        cuts = (values[1:] + values[:-1]) / 2
        if candidates is not None:
            cuts = np.unique(np.quantile(X[:, j], np.linspace(0.02, 0.98, candidates)))
        for t in cuts:
            go = X[:, j] <= t
            if go.all() or not go.any():
                continue
            best = min(best, child_errors(X[go], y[go], classes) + child_errors(X[~go], y[~go], classes))
    return 1 - best / len(y)


def main():
    out = {}
    for name, (X, y), candidates in (("board", board(400, 6), None),
                                     ("cancer", load_breast_cancer(return_X_y=True), 25)):
        classes = np.unique(y)
        greedy = float(np.mean(predict(grow(X, y, classes, max_depth=2), X, classes) == y))
        out[name] = (greedy, exhaustive(X, y, candidates))
    return out


if __name__ == "__main__":
    print(main())
