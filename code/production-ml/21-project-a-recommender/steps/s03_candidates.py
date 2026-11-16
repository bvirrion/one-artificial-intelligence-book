"""A recommender for MovieLens, end to end: the acceptance test first (chapter 21)."""
import numpy as np
from lab.evalstats import paired_bootstrap
from movies import (
    fitted,
    genres,
    half_step,
    histories,
    matrix,
    ratings,
    split,
    top_k,
    tower_model,
    tower_scores,
)

r = ratings()  # MovieLens ml-latest-small, cached locally
train, valid, test = split(r)
n_users, n_items = r.user.nunique(), r.item.nunique()
seen = histories(r[~r.index.isin(test.index)], n_users)  # train and validation
held = histories(test, n_users)  # each user's last five ratings


def recall(top, k=10):
    """Per user: the share of their five held-out movies among the top k."""
    return np.array([np.isin(h, t).mean()
                     for h, t in zip(held, top[:, :k], strict=True)])


def accept(name, system, baseline):
    """PASS when the system beats the baseline by more than the noise: the 95 % paired
    bootstrap interval of the mean difference lies above zero."""
    iv = paired_bootstrap(system, baseline, seed=0)
    verdict = "PASS" if iv.low > 0 else "FAIL"
    print(f"{name}: gain {iv.estimate:+.4f} [{iv.low:+.4f}, {iv.high:+.4f}] {verdict}")
    return iv.low > 0


popularity = np.bincount(train.item, minlength=n_items).astype(float)
models = fitted("train")  # ALS and two towers on the training data, cached
X, Y = models["X"], models["Y"]
C = matrix(r[~r.index.isin(test.index)], n_users, n_items) * 10.0
X = half_step(Y, C, 20.0)  # fold the validation ratings into the users' factors
towers = tower_model(models["towers"], n_items, genres(r)[0])
scores = {"popularity": np.tile(popularity, (n_users, 1)), "ALS": X @ Y.T,
          "two towers": tower_scores(towers, seen, n_items)}
top = {name: top_k(s, seen, 200) for name, s in scores.items()}
union = [np.union1d(a, b) for a, b in zip(top["ALS"], top["two towers"], strict=True)]
print("candidates        recall at 10   recall at 200")
for name, t in top.items():
    print(f"  {name:14s} {recall(t).mean():12.4f} {recall(t, 200).mean():15.4f}")
inside = np.mean([np.isin(h, c).mean() for h, c in zip(held, union, strict=True)])
print(f"  ALS and towers, 200 each: {np.mean([len(c) for c in union]):.1f} "
      f"candidates a user, recall {inside:.4f}")
