"""Exercise 7: Shapley values with the interventional value function, against the tree's cover."""
import itertools
from math import factorial

import numpy as np
import xgboost as xgb
from s10_shapley import one_tree, shapley


def interventional(booster, x, background, m=4):
    """v(S): the mean prediction when the features in S are set to x's and the others come from background rows."""
    def v(S):
        rows = background.copy()
        rows[:, list(S)] = x[list(S)]
        return float(booster.predict(xgb.DMatrix(rows, nthread=1), output_margin=True).mean())
    phi = np.zeros(m)
    for i in range(m):
        for size in range(m):
            for S in itertools.combinations([j for j in range(m) if j != i], size):
                phi[i] += factorial(size) * factorial(m - size - 1) / factorial(m) * (v(set(S) | {i}) - v(set(S)))
    return phi, v(set())


def main():
    booster, tree, X4 = one_tree()
    x = X4[7]
    phi_i, base = interventional(booster, x, X4[:4000])
    return np.round(shapley(tree, x), 4).tolist(), np.round(phi_i, 4).tolist(), round(base, 4)


if __name__ == "__main__":
    print(main())
