"""Exercise 1: a stronger baseline, the most rated movies of the year before each
user's last rating."""
import numpy as np
from moviekit import upto

s = upto("s05_offline", "for other in")
now = s.before.groupby("user").ts.max().to_numpy()
recent = np.zeros((s.n_users, s.n_items))
for u in range(s.n_users):
    window = s.before[(s.before.ts <= now[u]) & (s.before.ts > now[u] - s.YEAR)]
    recent[u] = np.bincount(window.item, minlength=s.n_items)
base = s.recall(s.top_k(recent, s.seen, 10))
print(f"popularity of the last year: recall at 10 {base.mean():.4f} "
      f"(all time {s.metrics['popularity'][0].mean():.4f})")
s.accept("system against the last year's popularity", s.metrics["system"][0], base)
