import itertools
import json
from math import factorial

import numpy as np
import xgboost as xgb
from s02_binner_fixed import table

FEATURES = [10, 1, 9, 4]  # alcohol, volatile acidity, sulphates, chlorides


def one_tree():
    X, y = table()
    X4 = X[:4000, FEATURES]
    params = {"objective": "binary:logistic", "max_depth": 3, "eta": 1.0, "base_score": 0.5, "nthread": 1}
    booster = xgb.train(params, xgb.DMatrix(X4, label=y[:4000], nthread=1), 1)
    return booster, json.loads(booster.get_dump(dump_format="json", with_stats=True)[0]), X4


def value(node, x, known):
    """E[f(x) | the features in 'known'], under the tree's cover: unknown splits average their children."""
    if "leaf" in node:
        return node["leaf"]
    left, right = node["children"]  # yes, then no
    j = int(node["split"][1:])
    if j in known:
        return value(left if x[j] < node["split_condition"] else right, x, known)
    return (left["cover"] * value(left, x, known) + right["cover"] * value(right, x, known)) / node["cover"]


def shapley(tree, x, m=4):
    """Every coalition of the other features, weighted by |S|! (m - |S| - 1)! / m!."""
    phi = np.zeros(m)
    for i in range(m):
        others = [j for j in range(m) if j != i]
        for size in range(m):
            for S in itertools.combinations(others, size):
                weight = factorial(size) * factorial(m - size - 1) / factorial(m)
                phi[i] += weight * (value(tree, x, set(S) | {i}) - value(tree, x, set(S)))
    return phi


if __name__ == "__main__":
    booster, tree, X4 = one_tree()
    x = X4[7]
    phi = shapley(tree, x)
    print("row 7:", ", ".join(f"{v:.3f}" for v in x))
    print("Shapley values:", ", ".join(f"{v:+.4f}" for v in phi))
    base, full = value(tree, x, set()), value(tree, x, {0, 1, 2, 3})
    print(f"E[f] = {base:.4f}; E[f] + sum = {base + phi.sum():.4f}; f(x) = {full:.4f}")
