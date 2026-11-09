import time

import numpy as np
from s02_binner_fixed import Binner, table
from s03_tree import Tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score


def forest(B, y, trees=100, max_depth=8, max_features=3, seed=0):
    """Bagged trees with a random subset of columns at each node; a leaf is the mean label of its rows."""
    rng = np.random.default_rng(seed)
    g, h = -y.astype(float), np.ones(len(y))  # with lambda 0, -G / H is the mean of y
    out = []
    for _ in range(trees):
        rows = rng.integers(0, len(y), len(y))  # a bootstrap sample
        out.append(Tree(max_depth, lam=0.0, max_features=max_features, rng=rng).fit(B, g, h, rows))
    return out


if __name__ == "__main__":
    X, y = table()
    Xa, Xb, ya, yb = X[:4000], X[4000:], y[:4000], y[4000:]
    binner = Binner().fit(Xa)
    Ba, Bb = binner.transform(Xa), binner.transform(Xb)
    start = time.perf_counter()
    ours = forest(Ba, ya)
    seconds = time.perf_counter() - start
    p = np.mean([t.predict(Bb) for t in ours], axis=0)
    print(f"our forest:          test AUC {roc_auc_score(yb, p):.4f}  ({seconds:.1f} s)")
    filled = np.nan_to_num(Xa, nan=-1.0), np.nan_to_num(Xb, nan=-1.0)  # scikit-learn's forest: missing as -1
    library = RandomForestClassifier(100, max_depth=8, max_features=3, n_jobs=1, random_state=0)
    library.fit(filled[0], ya)
    print(f"scikit-learn forest: test AUC {roc_auc_score(yb, library.predict_proba(filled[1])[:, 1]):.4f}")
