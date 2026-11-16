"""Exercise 8: each user's history cut to its last k ratings, or to its first k, at
serving time: from how many ratings does the system beat popularity?"""
import numpy as np
from moviekit import upto

s = upto("s10_cold", 'rows = stage("train", arrived)')
pop = s.recall(s.top_k(np.tile(s.popularity, (s.n_users, 1)), s.seen, 10)).mean()
print(f"popularity, all known ratings excluded: recall at 10 {pop:.4f}")
for end in ("last", "first"):
    for k in (1, 3, 5, 20):
        rank = s.before.groupby("user").cumcount(ascending=end == "first")
        rows = s.stage("train", s.before[rank < k])
        order = [c[np.argsort(-s.model.predict(f), kind="stable")] for c, f in rows]
        top = [o[~np.isin(o, h)][:10] for o, h in zip(order, s.seen, strict=True)]
        r = np.mean([np.isin(h, t).mean() for h, t in zip(s.held, top, strict=True)])
        print(f"{end:5s} {k:2d} ratings: system recall at 10 {r:.4f}")
