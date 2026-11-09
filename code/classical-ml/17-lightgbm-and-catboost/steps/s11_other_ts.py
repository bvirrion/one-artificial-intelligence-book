import numpy as np
from s10_greedy_ts import auc_pair, greedy_ts, table


def kfold_ts(ids, y, folds=5, seed=0):
    """Each row's statistic from the other folds only."""
    fold = np.random.default_rng(seed).integers(0, folds, len(y))
    out = np.empty(len(y))
    for f in range(folds):
        out[fold == f] = greedy_ts(ids[fold != f], y[fold != f], ids[fold == f])
    return out


def leave_one_out_ts(ids, y, a=1.0):
    """Each row's statistic from every other row: its own label removed."""
    sums = np.bincount(ids, y, 1500)[ids] - y
    counts = np.bincount(ids, minlength=1500)[ids] - 1
    return (sums + a * y.mean()) / (counts + a)


if __name__ == "__main__":
    Xa, Xb, ya, yb, ida, idb = table()
    test_ts = greedy_ts(ida, ya, idb)
    print("target statistic       train AUC  test AUC")
    h = len(ya) // 2  # hold-out: statistics from the first half, the model trained on the second
    print("hold-out          {:14.3f} {:9.3f}".format(
        *auc_pair(np.c_[Xa[h:], greedy_ts(ida[:h], ya[:h], ida[h:])], ya[h:], np.c_[Xb, test_ts], yb)))
    print("5-fold            {:14.3f} {:9.3f}".format(
        *auc_pair(np.c_[Xa, kfold_ts(ida, ya)], ya, np.c_[Xb, test_ts], yb)))
    print("leave-one-out     {:14.3f} {:9.3f}".format(
        *auc_pair(np.c_[Xa, leave_one_out_ts(ida, ya)], ya, np.c_[Xb, test_ts], yb)))
    const = np.zeros(len(ya), dtype=int)  # one category for every row: a column with nothing in it
    loo = leave_one_out_ts(const, ya)
    print(f"leave-one-out on a constant column: label 1 rows get at most {loo[ya == 1].max():.5f},"
          f" label 0 rows at least {loo[ya == 0].min():.5f}")
    print("five columns plus that one {:6.3f} {:9.3f}".format(
        *auc_pair(np.c_[Xa, loo], ya, np.c_[Xb, np.full(len(yb), ya.mean())], yb)))
