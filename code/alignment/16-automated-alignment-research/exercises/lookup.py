"""Exercise 3: a lookup table is not an explanation. For every live feature, predict its
held-out activation by its mean activation on the training text at the same current token
(one table), or at the same two tokens (another), and compare the correlation on every
held-out position with s07's explanations. About two minutes."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from explain import Codes, correlation, explain, score  # noqa: E402

train, held = Codes("train"), Codes("val", seed=2)
V = 1 + int(max(train.cur.max(), held.cur.max()))


def table(keys_train, keys_held, a_train):
    """The mean training activation of each key, read at the held-out keys (0 if unseen)."""
    sums = np.bincount(keys_train, weights=a_train, minlength=V * V + V)
    counts = np.bincount(keys_train, minlength=V * V + V)
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return means[keys_held]


pair_train = (train.prev + 1) * V + train.cur  # prev = -1 at a window's start: its own row
pair_held = (held.prev + 1) * V + held.cur
rows = []
for j in range(1024):
    a = held.codes[:, j]
    if (a > 0).sum() < 20:
        continue
    rule, _ = explain(train.codes[:, j], train.cur, train.prev, ("token", "after", "pair"), 2000)
    rows.append((score(rule, a, held.cur, held.prev, "all"),
                 correlation(table(train.cur, held.cur, train.codes[:, j]), a),
                 correlation(table(pair_train, pair_held, train.codes[:, j]), a)))
rows = np.array(rows)
print(f"{len(rows)} features; correlation on every held-out position")
print("predictor                          median   above 0.8")
for name, col in (("explanation (s07)", 0), ("table of one token", 1), ("table of two tokens", 2)):
    print(f"{name:34} {np.median(rows[:, col]):6.2f} {np.mean(rows[:, col] > 0.8):11.2f}")
print(f"two-token table above the explanation on {np.mean(rows[:, 2] > rows[:, 0]):.2f}")
