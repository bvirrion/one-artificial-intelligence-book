"""A recommender for MovieLens, end to end: the acceptance test first (chapter 21)."""
import numpy as np
import pandas as pd
from lab.evalstats import paired_bootstrap
from movies import histories, ratings, split, top_k

r = ratings()  # MovieLens ml-latest-small, cached locally
train, valid, test = split(r)
n_users, n_items = r.user.nunique(), r.item.nunique()
seen = histories(r[~r.index.isin(test.index)], n_users)  # train and validation
held = histories(test, n_users)  # each user's last five ratings


def recall(top):
    """Per user: the share of their five held-out movies among the top 10."""
    return np.array([np.isin(h, t).mean()
                     for h, t in zip(held, top[:, :10], strict=True)])


def accept(name, system, baseline):
    """PASS when the system beats the baseline by more than the noise: the 95 % paired
    bootstrap interval of the mean difference lies above zero."""
    iv = paired_bootstrap(system, baseline, seed=0)
    verdict = "PASS" if iv.low > 0 else "FAIL"
    print(f"{name}: gain {iv.estimate:+.4f} [{iv.low:+.4f}, {iv.high:+.4f}] {verdict}")
    return iv.low > 0


popularity = np.bincount(train.item, minlength=n_items).astype(float)
day = pd.to_datetime(r.ts, unit="s").dt.date
print(f"{len(r):,} ratings by {n_users} users of {n_items:,} movies, "
      f"{day.min()} to {day.max()}")
print(f"split by time within each user: train {len(train):,}, validation "
      f"{len(valid):,}, test {len(test):,}")
for name, part in (("validation", valid), ("test", test)):
    new = popularity[part.item] == 0
    print(f"  {name}: {new.mean():.3f} of its ratings are of movies not in train")
later = (train.ts.to_numpy() > np.median(test.ts)).mean()
print(f"  training ratings later than the median test rating: {later:.3f}")
base = recall(top_k(np.tile(popularity, (n_users, 1)), seen, 10))
print(f"popularity baseline: recall at 10 {base.mean():.4f} over {n_users} users")
accept("offline, popularity against itself", base, base)
