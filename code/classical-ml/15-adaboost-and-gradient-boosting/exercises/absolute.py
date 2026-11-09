"""Exercise 5: squared loss against absolute loss, when a few labels are wild."""
import numpy as np
from s06_residuals import friedman
from sklearn.tree import DecisionTreeRegressor


def boost(X, y, residual, start, rounds=300, rate=0.1):
    F = np.full(len(y), start)
    trees = []
    for _ in range(rounds):
        tree = DecisionTreeRegressor(max_depth=2, random_state=0).fit(X, residual(y, F))
        if residual is np.subtract:
            F += rate * tree.predict(X)
        else:  # absolute loss: the leaf moves by the median of its rows' residuals, as scikit-learn does
            leaf = tree.apply(X)
            values = {k: np.median((y - F)[leaf == k]) for k in np.unique(leaf)}
            tree.leaf_values = values
            F += rate * np.array([values[k] for k in leaf])
        trees.append(tree)
    return trees


def predict(trees, X, start, rate=0.1):
    out = np.full(len(X), start)
    for tree in trees:
        if hasattr(tree, "leaf_values"):
            out += rate * np.array([tree.leaf_values[k] for k in tree.apply(X)])
        else:
            out += rate * tree.predict(X)
    return out


def main():
    Xa, ya = friedman(2000, 0)
    Xb, yb = friedman(2000, 1)
    wild = np.random.default_rng(0).random(len(ya)) < 0.05  # planted: one label in twenty is off by 50
    yw = ya + 50 * wild
    squared = boost(Xa, yw, np.subtract, yw.mean())
    absolute = boost(Xa, yw, lambda y, F: np.sign(y - F), np.median(yw))
    out = {}
    for name, trees, start in (("squared", squared, yw.mean()), ("absolute", absolute, np.median(yw))):
        error = yb - predict(trees, Xb, start)
        out[name] = (float(np.median(np.abs(error))), float(np.mean(error)))
    return out, int(wild.sum())


if __name__ == "__main__":
    print(main())
