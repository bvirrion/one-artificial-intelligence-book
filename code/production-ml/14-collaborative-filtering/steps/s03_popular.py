"""Collaborative filtering on the generated shop's catalogue (chapter 14)."""
import numpy as np
import scipy.sparse as sp
from lab.rankmetrics import bootstrap, recall_at_k
from lab.recsim import make_recsim

world = make_recsim(seed=0)  # generated: 5,000 users, 2,000 items, 120 days
log = world.log()


def matrix(frame):
    """The user-item matrix: views of each item by each user, summed."""
    return sp.csr_matrix((np.ones(len(frame)), (frame.user, frame.item)),
                         shape=(world.n_users, world.n_items))


def leave_last_out(log):
    """Each user's last view is the test and the views before it train. A last view of
    an item seen before is dropped: a recommender of new items cannot hit it."""
    last = log.groupby("user").tail(1)
    train = log.drop(last.index)
    seen, trained = set(zip(train.user, train.item, strict=True)), set(train.user)
    keep = [(u, i) not in seen and u in trained
            for u, i in zip(last.user, last.item, strict=True)]
    return train, last[keep]


def top_k(scores, users, R, k=20):
    """Each user's k best-scored items among those they have not viewed in R."""
    s = np.array(scores, dtype=float)
    s[R[users].toarray() > 0] = -np.inf
    return np.argsort(-s, axis=1, kind="stable")[:, :k]


def report(name, scores):
    recall = recall_at_k(top_k(scores, users, R), held, 20)
    mean, low, high = bootstrap(recall)
    print(f"  {name:14s} recall at 20 {mean:.4f} [{low:.4f}, {high:.4f}]")


train, test = leave_last_out(log)
R = matrix(train)
users, held = test.user.to_numpy(), test.item.to_numpy()
popularity = np.asarray(R.sum(axis=0)).ravel()


print(f"{len(train):,} training views; {len(test):,} users with a new item held out")
report("popularity", np.tile(popularity, (len(users), 1)))
