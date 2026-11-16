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


def half_step(Y, C, reg):
    """One side's factors with the other's fixed: for each row, a ridge regression on Y
    of preference 1 for its viewed items, weight 1 + C, and 0 for the rest, via Y'Y."""
    f = Y.shape[1]
    YtY, out = Y.T @ Y, np.empty((C.shape[0], f))
    for r in range(C.shape[0]):
        lo, hi = C.indptr[r], C.indptr[r + 1]
        idx, c = C.indices[lo:hi], C.data[lo:hi]
        Yi = Y[idx]
        out[r] = np.linalg.solve(YtY + (Yi.T * c) @ Yi + reg * np.eye(f), (1 + c) @ Yi)
    return out


def als(R, f=16, reg=50.0, iters=10, seed=0, verbose=False):
    """Alternating least squares on the weighted loss: users, then items, each exact."""
    C = R.tocsr().astype(float)
    C.data = ALPHA * C.data  # confidence minus 1, on the viewed pairs only
    Ct = C.T.tocsr()
    rng = np.random.default_rng(seed)
    X, Y = rng.normal(0, 0.01, (R.shape[0], f)), rng.normal(0, 0.01, (R.shape[1], f))
    for it in range(iters):
        X = half_step(Y, C, reg)
        Y = half_step(X, Ct, reg)
        if verbose and it in (0, 1, 2, 4, iters - 1):
            loss = weighted_loss(X, Y, R, reg)
            print(f"  iteration {it + 1:2d}: weighted loss {loss:,.0f}")
    return X, Y

X, Y = als(R)
X2, Y2 = als(R, f=2)
MODELS = {"popularity": np.tile(popularity, (len(users), 1)), "svd, 16": svd,
          "als, 16": X[users] @ Y.T, "als, 2": X2[users] @ Y2.T,
          "oracle": world.utility(users, np.arange(world.n_items))}
TOP100 = np.argsort(-popularity, kind="stable")[:100]


def fold_in(seen, Y, reg=50.0):
    """A new user's factors from the items they viewed, Y fixed: one ridge solve."""
    items, views = np.unique(seen, return_counts=True)
    Yi, c = Y[items], ALPHA * views
    A = Y.T @ Y + (Yi.T * c) @ Yi + reg * np.eye(Y.shape[1])
    return np.linalg.solve(A, (1 + c) @ Yi)

views = np.asarray(R.sum(axis=0)).ravel()
category = world.items().category.cat.codes.to_numpy()  # what the shop knows of an item
known, never = np.flatnonzero(views >= 20), np.flatnonzero(views == 0)
centre = np.array([Y[known[category[known] == k]].mean(axis=0)
                   for k in range(category.max() + 1)])
truth = world.affinity(np.arange(world.n_users), np.arange(world.n_items))  # hidden


def agreement(items, rows):
    """Mean over items of the correlation, across users, of X @ row with true taste."""
    pairs = zip(items, rows, strict=True)
    return np.mean([np.corrcoef(X @ row, truth[:, i])[0, 1] for i, row in pairs])


print(f"items with no training view: {len(never)}; launched after day 0: "
      f"{(world.launch[never] > 0).sum()}")
print(f"their rows of Y are all zero: {not Y[never].any()}")
print("correlation of the scores with the users' true taste, across users")
print(f"  a known item, its own row:            {agreement(known, Y[known]):.3f}")
print(f"  a known item, its category's mean:    "
      f"{agreement(known, centre[category[known]]):.3f}")
print(f"  a never-viewed item, category's mean: "
      f"{agreement(never, centre[category[never]]):.3f}")
