"""Exercise 7: squared-loss boosting is stable for rates between 0 and 2, at a fixed partition."""
import numpy as np
from s06_residuals import friedman
from sklearn.tree import DecisionTreeRegressor


def main():
    Xa, ya = friedman(2000, 0)
    tree = DecisionTreeRegressor(max_depth=2, random_state=0).fit(Xa, ya - ya.mean())
    leaf = tree.apply(Xa)
    out = {}
    for rate in (1.0, 1.9, 2.0, 2.1):
        r = ya - ya.mean()
        mses = []
        for _ in range(50):  # the same four leaves every round: only the leaf means move
            means = {k: r[leaf == k].mean() for k in np.unique(leaf)}
            r = r - rate * np.array([means[k] for k in leaf])
            mses.append(float(np.mean(r**2)))
        out[rate] = (mses[0], mses[-1])
    within = sum(((ya[leaf == k] - ya[leaf == k].mean()) ** 2).sum() for k in np.unique(leaf)) / len(ya)
    return out, float(within)


if __name__ == "__main__":
    print(main())
