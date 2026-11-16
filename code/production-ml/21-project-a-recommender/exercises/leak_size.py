"""Exercise 5: what the leaky candidate models know about the validation ratings."""
import numpy as np
from moviekit import upto

s = upto("s04_ranker", "serve = ")
held = s.histories(s.valid, s.n_users)
for kind, seen_by in (("train", "train only"), ("leak", "train and validation")):
    rows = s.stage(kind, s.train)
    for name, j in (("two towers", 0), ("ALS", 1)):
        top = [c[np.argsort(-f[:, j], kind="stable")[:10]] for c, f in rows]
        r = np.mean([np.isin(h, t).mean() for h, t in zip(held, top, strict=True)])
        print(f"models fitted on {seen_by:20s} {name:10s} recall at 10 on the "
              f"validation {r:.4f}")
