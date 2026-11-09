"""Exercise 3: with fewer distinct values than bins, hist and exact find the same partitions."""
import numpy as np
import xgboost as xgb


def main(levels=50):
    rng = np.random.default_rng(0)
    X = rng.integers(0, levels, (3000, 5)).astype(float)  # generated: five columns of whole numbers
    y = (X[:, 0] + X[:, 1] + rng.normal(0, 10, 3000) > levels).astype(float)
    data = xgb.DMatrix(X, label=y, nthread=1)
    preds = {}
    for method in ("exact", "hist"):
        params = {"objective": "binary:logistic", "tree_method": method, "max_depth": 4, "nthread": 1}
        preds[method] = xgb.train(params, data, 30).predict(data, output_margin=True)
    return float(np.abs(preds["exact"] - preds["hist"]).max())


if __name__ == "__main__":
    print(main(50), main(1000))
