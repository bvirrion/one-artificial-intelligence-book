"""Exercise 2: gamma against the gain the library prints, on the eight rows of the chapter."""
import xgboost as xgb
from s02_leaf_weight import x, y


def main():
    data = xgb.DMatrix(x[:, None], label=y, nthread=1)
    out = {}
    for gamma in (0.0, 1.0, 2.1, 2.2):
        params = {"objective": "binary:logistic", "tree_method": "exact", "base_score": 0.5, "max_depth": 1,
                  "eta": 1.0, "min_child_weight": 0.0, "gamma": gamma, "nthread": 1}
        dump = xgb.train(params, data, 1).get_dump()[0]
        out[gamma] = dump.count("leaf=")
    return out


if __name__ == "__main__":
    print(main())
