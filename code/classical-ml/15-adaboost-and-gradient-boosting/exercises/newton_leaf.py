"""Exercise 6: logistic boosting with Newton leaf values, sum of residuals over sum of p(1 - p), against means."""
import numpy as np
from s07_logistic import log_loss
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor


def boost(Xa, ya, Xb, rounds, newton, rate=0.1):
    F0 = np.log(ya.mean() / (1 - ya.mean()))
    F, G = np.full(len(ya), F0), np.full(len(Xb), F0)
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-F))
        r = ya - p
        tree = DecisionTreeRegressor(max_depth=2, random_state=0).fit(Xa, r)
        leaf_a, leaf_b = tree.apply(Xa), tree.apply(Xb)
        values = {}
        for k in np.unique(leaf_a):
            rows = leaf_a == k
            values[k] = r[rows].sum() / max((p * (1 - p))[rows].sum(), 1e-12) if newton else r[rows].mean()
        F += rate * np.array([values[k] for k in leaf_a])
        G += rate * np.array([values.get(k, 0.0) for k in leaf_b])
    return F, G


def main():
    X, y = load_breast_cancer(return_X_y=True)
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
    out = {}
    for rounds in (20, 50, 200):
        for newton in (False, True):
            F, G = boost(Xa, ya, Xb, rounds, newton)
            out[(rounds, newton)] = (log_loss(ya, F), log_loss(yb, G))
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, [round(x, 3) for x in v])
