import numpy as np
from s02_binner_fixed import Binner, table
from s03_tree import Tree


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def boost(B, y, rounds=100, eta=0.3, max_depth=3, lam=1.0, hessian=lambda p: p * (1 - p), nbins=256):
    """Newton boosting for the log-loss: each tree fits g = p - y with h = p(1 - p)."""
    margin, trees, losses = np.zeros(len(y)), [], []
    for _ in range(rounds):
        p = sigmoid(margin)
        tree = Tree(max_depth, lam, nbins=nbins).fit(B, p - y, hessian(p))
        margin += eta * tree.predict(B)
        trees.append(tree)
        p = sigmoid(margin)
        losses.append(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))))
    return trees, losses


def predict_margin(trees, B, eta=0.3):
    return eta * sum(t.predict(B) for t in trees)


if __name__ == "__main__":
    X, y = table()
    Xa, ya = X[:4000], y[:4000]
    trees, losses = boost(Binner().fit(Xa).transform(Xa), ya)
    print("training log-loss after rounds 1, 10, 50, 100:", [round(losses[t - 1], 4) for t in (1, 10, 50, 100)])
