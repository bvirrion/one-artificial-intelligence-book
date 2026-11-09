import numpy as np
from s10_greedy_ts import auc_pair, greedy_ts, table


def ordered_ts(ids, y, seed=0, a=1.0):
    """Visit the rows in a random order; each row sees only the labels of earlier rows with its ID."""
    p = y.mean()
    sums, counts = {}, {}
    out = np.empty(len(y))
    for i in np.random.default_rng(seed).permutation(len(y)):
        k = ids[i]
        out[i] = (sums.get(k, 0.0) + a * p) / (counts.get(k, 0) + a)
        sums[k] = sums.get(k, 0.0) + y[i]
        counts[k] = counts.get(k, 0) + 1
    return out


if __name__ == "__main__":
    ids, y = np.zeros(5, dtype=int), np.array([1, 0, 1, 1, 0])  # one ID, five rows; the prior is the mean, 0.6
    ts = ordered_ts(ids, y, seed=1)
    for i in np.random.default_rng(1).permutation(5):
        print(f"row {i}: label {y[i]}, statistic {ts[i]:.3f}")
    Xa, Xb, ya, yb, ida, idb = table()
    print("ordered statistic: train AUC {:.3f}, test AUC {:.3f}".format(
        *auc_pair(np.c_[Xa, ordered_ts(ida, ya)], ya, np.c_[Xb, greedy_ts(ida, ya, idb)], yb)))
