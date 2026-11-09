"""Exercise 6: K-fold target statistics on a constant column, from K = 2 to leave-one-out."""
import numpy as np
from s10_greedy_ts import table
from s11_other_ts import kfold_ts, leave_one_out_ts
from sklearn.metrics import roc_auc_score


def main():
    _, _, ya, _, _, _ = table()
    const = np.zeros(len(ya), dtype=int)
    out = {k: float(roc_auc_score(ya, kfold_ts(const, ya, folds=k))) for k in (2, 5, 20, 200)}
    out["leave-one-out"] = float(roc_auc_score(ya, leave_one_out_ts(const, ya)))
    return out


if __name__ == "__main__":
    print(main())
