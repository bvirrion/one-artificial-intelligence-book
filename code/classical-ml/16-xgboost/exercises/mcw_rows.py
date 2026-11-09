"""Exercise 8: min_child_weight counts confidence, not rows. The smallest node that may split, measured."""
import numpy as np
import xgboost as xgb


def splits(n, p0, mcw=1.0):
    """n rows at prior p0, half of them with x = 0 and label 0, half with x = 1 and label 1: does a split happen?"""
    x = np.repeat([0.0, 1.0], n // 2)
    y = x.copy()
    params = {"objective": "binary:logistic", "tree_method": "exact", "base_score": p0, "max_depth": 1,
              "min_child_weight": mcw, "nthread": 1}
    return xgb.train(params, xgb.DMatrix(x[:, None], label=y, nthread=1), 1).get_dump()[0].count("leaf=") == 2


def main():
    out = {}
    for p0 in (0.5, 0.9, 0.99):
        smallest = next(n for n in range(2, 2000, 2) if splits(n, p0))
        out[p0] = (smallest, float(2 * np.ceil(1 / (p0 * (1 - p0)) - 1e-9)))
    return out


if __name__ == "__main__":
    print(main())
