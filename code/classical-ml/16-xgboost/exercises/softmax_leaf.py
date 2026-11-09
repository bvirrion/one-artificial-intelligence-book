"""Exercise 7: one round of multi:softprob on the iris table, against the leaf formula, to find the Hessian used."""
import json

import numpy as np
import xgboost as xgb
from sklearn.datasets import load_iris


def main():
    X, y = load_iris(return_X_y=True)
    params = {"objective": "multi:softprob", "num_class": 3, "tree_method": "exact", "max_depth": 1, "eta": 1.0,
              "lambda": 0.0, "min_child_weight": 0.0, "base_score": 0.5, "nthread": 1}
    booster = xgb.train(params, xgb.DMatrix(X, label=y, nthread=1), 1)
    tree = json.loads(booster.get_dump(dump_format="json", with_stats=True)[0])  # the tree of class 0
    p = np.full(len(y), 1 / 3)  # three equal margins
    g = p - (y == 0)
    left = X[:, int(tree["split"][1:])] < tree["split_condition"]
    rows = {}
    for name, h in (("p(1 - p)", p * (1 - p)), ("2 p(1 - p)", 2 * p * (1 - p))):
        rows[name] = (float(h.sum()), float(-g[left].sum() / h[left].sum()))
    library = (tree["cover"], tree["children"][0]["leaf"])
    return library, rows, tree["split"]


if __name__ == "__main__":
    print(main())
