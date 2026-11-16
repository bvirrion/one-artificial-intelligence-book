"""Collaborative filtering on the generated shop's catalogue (chapter 14)."""
import numpy as np
import scipy.sparse as sp
from lab.rankmetrics import bootstrap, recall_at_k
from lab.recsim import make_recsim
from scipy.sparse.linalg import svds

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

B = (R > 0).astype(float)  # viewed or not
u, s, vt = svds(B, k=16)  # the 16 largest singular values and their vectors
svd = (u[users] * s) @ vt


def mf_observed(B, f=16, epochs=20, lr=0.05, reg=0.01, seed=0):
    """Matrix factorisation by SGD on the viewed pairs only, each with a target of 1."""
    rng = np.random.default_rng(seed)
    X, Y = rng.normal(0, 0.1, (B.shape[0], f)), rng.normal(0, 0.1, (B.shape[1], f))
    rows, cols = B.nonzero()
    for _ in range(epochs):
        for batch in np.array_split(rng.permutation(len(rows)), len(rows) // 1_000):
            r, c = rows[batch], cols[batch]
            err = 1 - (X[r] * Y[c]).sum(axis=1)
            gx, gy = err[:, None] * Y[c] - reg * X[r], err[:, None] * X[r] - reg * Y[c]
            np.add.at(X, r, lr * gx)
            np.add.at(Y, c, lr * gy)
    return X, Y


ALPHA = 10.0  # a viewed pair's confidence: 1 + ALPHA times its views


def weighted_loss(X, Y, R, reg):
    """Hu, Koren and Volinsky's loss over all 10 million pairs, without building them:
    every score squared, as if no pair were viewed, then each viewed pair corrected."""
    coo = R.tocoo()
    pred = (X[coo.row] * Y[coo.col]).sum(axis=1)
    c = 1 + ALPHA * coo.data
    every = np.sum((X.T @ X) * (Y.T @ Y))  # the sum over all pairs of score squared
    viewed = np.sum(c * (1 - pred) ** 2 - pred ** 2)
    return every + viewed + reg * (np.sum(X ** 2) + np.sum(Y ** 2))


Xo, Yo = mf_observed(B)
zero = np.zeros((R.shape[0], 16)), np.zeros((R.shape[1], 16))
print(f"weighted loss, all scores 0: {weighted_loss(*zero, R, 0):,.0f}")
print(f"weighted loss, observed-only factors: {weighted_loss(Xo, Yo, R, 0):,.0f}")
print(f"weighted loss, svd factors: {weighted_loss(u * s, vt.T, R, 0):,.0f}")
