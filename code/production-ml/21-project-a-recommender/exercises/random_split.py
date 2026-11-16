"""Exercise 6: a random split in place of the split by time, for popularity and ALS."""
import numpy as np
from moviekit import upto
from movies import HELD, als, half_step, matrix

s = upto("s02_data", "popularity = ")
rng = np.random.default_rng(0)
order = s.r.assign(key=rng.random(len(s.r))).sort_values(["user", "key"])
back = order.groupby("user").cumcount(ascending=False)
splits = {"by time": (s.train, s.test),
          "random": (order[back >= 2 * HELD], order[back < HELD])}
for name, (train, test) in splits.items():
    seen = s.histories(s.r[~s.r.index.isin(test.index)], s.n_users)
    held = s.histories(test, s.n_users)
    X, Y = als(matrix(train, s.n_users, s.n_items))
    X = half_step(Y, matrix(s.r[~s.r.index.isin(test.index)], s.n_users,
                                s.n_items) * 10.0, 20.0)
    pop = np.tile(np.bincount(train.item, minlength=s.n_items), (s.n_users, 1))
    for model, scores in (("popularity", pop), ("ALS", X @ Y.T)):
        top = s.top_k(scores, seen, 10)
        r = np.mean([np.isin(h, t).mean() for h, t in zip(held, top, strict=True)])
        print(f"{name:8s} split: {model:10s} recall at 10 {r:.4f}")
