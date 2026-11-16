"""Exercise 4: the ranker retrained without each of its six features in turn."""
import lightgbm as lgb
import numpy as np
from moviekit import upto

s = upto("s05_offline", "model, _ = ")
rows = s.stage("train", s.train)
held = s.histories(s.valid, s.n_users)
labels = np.concatenate([np.isin(c, h) for (c, _), h in zip(rows, held, strict=True)])
groups = [len(c) for c, _ in rows]
X = np.vstack([f for _, f in rows])
NAMES = ["tower score", "ALS score", "popularity", "last year", "genre match",
         "history length"]
print("the full ranker, all six features: test recall at 10 0.0715 (s05)")
for drop in range(6):
    keep = [j for j in range(6) if j != drop]
    m = lgb.train(s.LGB, lgb.Dataset(X[:, keep], labels, group=groups), 200)
    r = s.recall(s.ranked(lambda f, m=m, keep=keep: m.predict(f[:, keep]))).mean()
    print(f"without {NAMES[drop]:15s} "
          f"test recall at 10 {r:.4f}")
