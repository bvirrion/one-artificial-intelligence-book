import numpy as np
from sklearn.datasets import make_friedman1
from sklearn.tree import DecisionTreeRegressor


def friedman(n, seed):
    """scikit-learn's generator of Friedman's first test function: 10 columns, 5 used, plus noise."""
    return make_friedman1(n_samples=n, noise=1.0, random_state=seed)


def boost_squares(X, y, rounds, rate=0.1, depth=2):
    """Start from the mean; each tree fits what is left; add a fraction `rate` of it."""
    f0 = y.mean()
    F = np.full(len(y), f0)
    trees = []
    for _ in range(rounds):
        tree = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X, y - F)
        F += rate * tree.predict(X)
        trees.append(tree)
    return f0, trees


def predict(f0, trees, X, rate=0.1):
    return f0 + rate * sum(tree.predict(X) for tree in trees)


if __name__ == "__main__":
    Xa, ya = friedman(2000, 0)
    Xb, yb = friedman(2000, 1)
    f0, trees = boost_squares(Xa, ya, 500)
    print("rounds  train MSE  test MSE")
    for t in (0, 1, 10, 50, 100, 300, 500):
        print(f"{t:6d} {np.mean((ya - predict(f0, trees[:t], Xa)) ** 2):10.3f}"
              f" {np.mean((yb - predict(f0, trees[:t], Xb)) ** 2):9.3f}")
    print(f"noise variance of the generator: 1.000; variance of the test labels: {yb.var():.3f}")
