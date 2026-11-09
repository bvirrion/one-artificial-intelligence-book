"""Exercise 8: comparisons per prediction, LightGBM's leaf-wise trees against CatBoost's oblivious ones."""
import lightgbm as lgb
import numpy as np
from sklearn.datasets import load_breast_cancer


def leaf_depths(node, depth=0):
    if "leaf_index" in node:
        return {node["leaf_index"]: depth}
    out = leaf_depths(node["left_child"], depth + 1)
    out.update(leaf_depths(node["right_child"], depth + 1))
    return out


def main():
    X, y = load_breast_cancer(return_X_y=True)
    model = lgb.LGBMClassifier(n_estimators=100, n_jobs=1, verbose=-1).fit(X, y)
    trees = model.booster_.dump_model()["tree_info"]
    leaves = model.predict(X, pred_leaf=True)  # the leaf each row reaches in each tree
    per_row = np.zeros(len(y))
    deepest = 0
    for t, tree in enumerate(trees):
        depths = leaf_depths(tree["tree_structure"])
        per_row += np.array([depths[k] for k in leaves[:, t]])
        deepest = max(deepest, max(depths.values()))
    return float(per_row.mean() / len(trees)), deepest, len(trees)


if __name__ == "__main__":
    print(main())
