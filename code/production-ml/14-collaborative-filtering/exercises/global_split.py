"""A global time split: train on days 0-99, test each user's first view of a new item on
days 100-119; popularity over all training days against the last 14."""
import cfkit as K
import numpy as np
from lab.rankmetrics import recall_at_k

log = K.log
train, later = log[log.day < 100], log[log.day >= 100]
R = K.matrix(train)
seen = set(zip(train.user, train.item, strict=True))
fresh = later[[(u, i) not in seen for u, i in zip(later.user, later.item, strict=True)]]
first = fresh.groupby("user").head(1)
first = first[first.user.isin(set(train.user))]
users, held = first.user.to_numpy(), first.item.to_numpy()
recent = K.matrix(train[train.day >= 86])
X, Y = K.als(R)
print(f"{len(users):,} users with a new item on days 100-119")
for name, s in (("popularity, all days", np.asarray(R.sum(axis=0)).ravel()),
                ("popularity, last 14 days", np.asarray(recent.sum(axis=0)).ravel()),
                ("als, 16", None)):
    scores = X[users] @ Y.T if s is None else np.tile(s, (len(users), 1))
    print(f"  {name:25s} recall at 20 {recall_at_k(K.top_k(scores, users, R), held, 20).mean():.4f}")
