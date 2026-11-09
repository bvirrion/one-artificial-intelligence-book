"""Exercise 3: the smallest table on which LightGBM's defaults make a split, and with min_child_samples lowered."""
import lightgbm as lgb
import numpy as np


def splits(n, **params):
    x = np.arange(n, dtype=float)[:, None]
    y = (x[:, 0] >= n / 2).astype(int)  # generated: perfectly separable at the middle
    model = lgb.LGBMClassifier(n_estimators=1, n_jobs=1, verbose=-1, **params).fit(x, y)
    return model.booster_.dump_model()["tree_info"][0]["num_leaves"] > 1


def children(n):
    """Rows in the two leaves of the first tree, with the defaults."""
    x = np.arange(n, dtype=float)[:, None]
    y = (x[:, 0] >= n / 2).astype(int)
    root = lgb.LGBMClassifier(n_estimators=1, n_jobs=1, verbose=-1).fit(x, y).booster_.dump_model()
    root = root["tree_info"][0]["tree_structure"]
    return root["left_child"]["leaf_count"], root["right_child"]["leaf_count"]


def main():
    default = next(n for n in range(2, 200, 2) if splits(n))
    lowered = next(n for n in range(2, 200, 2) if splits(n, min_child_samples=2, min_data_in_bin=1))
    return default, lowered, children(default)


if __name__ == "__main__":
    print(main())
