import numpy as np
from s01_one_tree import table
from s03_bagging import bag, vote


def report(Xa, Xb, ya, yb, max_features, trees=100):
    fitted, _ = bag(Xa, ya, trees, max_features=max_features)
    right = np.array([tree.predict(Xb) == yb for tree in fitted], dtype=float)  # one row per tree
    corr = np.corrcoef(right)
    pairs = corr[np.triu_indices(trees, 1)]
    return right.mean(), np.mean(pairs), np.mean((vote(fitted, Xb) > 0.5) == yb)


if __name__ == "__main__":
    Xa, Xb, ya, yb = table()
    print("columns tried  mean tree  correlation  forest")
    for m in (1, 2, 4, 8, 20):  # 20 is every column: plain bagging
        tree_acc, rho, forest = report(Xa, Xb, ya, yb, m)
        print(f"{m:13d} {tree_acc:10.3f} {rho:12.3f} {forest:7.3f}")
