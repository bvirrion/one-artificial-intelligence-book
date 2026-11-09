"""Exercise 4: with alpha, the leaf weight is soft-thresholded: -sign(G) max(|G| - alpha, 0) / (H + lambda)."""
import numpy as np
import xgboost as xgb
from s02_leaf_weight import x, y


def by_hand(G, H, alpha, lam):
    return float(-np.sign(G) * max(abs(G) - alpha, 0.0) / (H + lam))


def main():
    data = xgb.DMatrix(x[:, None], label=y, nthread=1)
    out = {}
    for alpha in (0.0, 0.5, 1.0, 2.0):
        params = {"objective": "binary:logistic", "tree_method": "exact", "base_score": 0.5, "max_depth": 1,
                  "eta": 1.0, "min_child_weight": 0.0, "alpha": alpha, "lambda": 1.0, "nthread": 1}
        dump = xgb.train(params, data, 1).get_dump()[0]
        leaves = [float(part.split()[0].rstrip(",")) for part in dump.split("leaf=")[1:]]
        out[alpha] = (leaves, [by_hand(1.0, 1.0, alpha, 1.0), by_hand(-2.0, 1.0, alpha, 1.0)])
    return out


if __name__ == "__main__":
    for row in main().items():
        print(row)
