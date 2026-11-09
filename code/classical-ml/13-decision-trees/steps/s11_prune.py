import copy

import numpy as np
from s03_grow import grow
from s04_predict import leaves, predict
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def cost(node):
    """Training rows misclassified by the leaves under this node."""
    if "feature" not in node:
        return node["counts"].sum() - node["counts"].max()
    return cost(node["left"]) + cost(node["right"])


def weakest(node):
    """The inner node whose removal costs the fewest errors per leaf saved, and that price."""
    if "feature" not in node:
        return np.inf, None
    own = (node["counts"].sum() - node["counts"].max() - cost(node)) / (leaves(node) - 1)
    best = min((own, node), weakest(node["left"]), weakest(node["right"]), key=lambda pair: pair[0])
    return best


def prune_path(tree, n):
    tree = copy.deepcopy(tree)
    path = [(0.0, copy.deepcopy(tree))]
    while "feature" in tree:
        price, node = weakest(tree)
        for key in ("feature", "threshold", "left", "right"):
            del node[key]  # the node becomes a leaf
        path.append((price / n, copy.deepcopy(tree)))
    return path


X, y = load_breast_cancer(return_X_y=True)
Xa, Xr, ya, yr = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
Xv, Xt, yv, yt = train_test_split(Xr, yr, test_size=0.5, random_state=0, stratify=yr)
flip = np.random.default_rng(0).random(len(ya)) < 0.1  # planted: one training label in ten is wrong
ya = np.where(flip, 1 - ya, ya)
classes = np.unique(y)
path = prune_path(grow(Xa, ya, classes), len(ya))
print("  alpha  leaves  train  valid")
for alpha, tree in path:
    print(f"{alpha:7.4f} {leaves(tree):6d} {np.mean(predict(tree, Xa, classes) == ya):6.3f}"
          f" {np.mean(predict(tree, Xv, classes) == yv):6.3f}")
valid = [np.mean(predict(tree, Xv, classes) == yv) for _, tree in path]
alpha, chosen = path[int(np.flatnonzero(np.isclose(valid, max(valid)))[-1])]  # ties: the smaller tree
print(f"chosen alpha {alpha:.4f}: {leaves(chosen)} leaves, test {np.mean(predict(chosen, Xt, classes) == yt):.3f};"
      f" unpruned test {np.mean(predict(path[0][1], Xt, classes) == yt):.3f}")
