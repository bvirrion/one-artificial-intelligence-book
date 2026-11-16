"""Chapter 21's data and models: MovieLens ml-latest-small, split by time within each
user, and the recommender's parts.

ratings() -> DataFrame user, item, rating, ts, sorted by user then time; split() ->
(train, valid, test): each user's last 5 ratings are the test, the 5 before them the
validation, the rest the training data. popularity, als and towers are the candidate
models of chapters 14 and 15, trained on the training data only.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / ".data-cache" / "movielens" / "ml-latest-small"  # approved, cached only
HELD = 5  # ratings per user in the test, and in the validation
H = 20  # history length for the user tower


def ratings():
    """Every rating, with users and rated movies renumbered from 0."""
    r = pd.read_csv(DATA / "ratings.csv")
    r["user"] = r.userId.astype("category").cat.codes.astype(np.int64)
    r["item"] = r.movieId.astype("category").cat.codes.astype(np.int64)
    r = r.rename(columns={"timestamp": "ts"})
    r = r[["user", "item", "rating", "ts", "movieId"]]
    return r.sort_values(["user", "ts", "item"], kind="stable").reset_index(drop=True)


def genres(r):
    """Each rated movie's genres, as a 0/1 matrix, with their names."""
    movies = pd.read_csv(DATA / "movies.csv").set_index("movieId")
    ids = r.drop_duplicates("item").sort_values("item").movieId
    names = sorted({g for s in movies.genres for g in s.split("|")})
    g = np.array([[n in movies.genres[m].split("|") for n in names] for m in ids])
    return g.astype(np.float32), names


def split(r):
    """By time within each user: the last HELD ratings are the test, the HELD before
    them the validation."""
    back = r.groupby("user").cumcount(ascending=False)  # 0 for each user's last rating
    return r[back >= 2 * HELD], r[(back >= HELD) & (back < 2 * HELD)], r[back < HELD]


def matrix(frame, n_users, n_items):
    return sp.csr_matrix((np.ones(len(frame)), (frame.user, frame.item)),
                         shape=(n_users, n_items))


def half_step(Y, C, reg):
    """Chapter 14's half step for every row at once (chapter 20's version)."""
    f, coo = Y.shape[1], C.tocoo()
    A = np.broadcast_to(Y.T @ Y + reg * np.eye(f), (C.shape[0], f, f)).copy()
    Yc = Y[coo.col]
    np.add.at(A, coo.row, coo.data[:, None, None] * Yc[:, :, None] * Yc[:, None, :])
    b = np.zeros((C.shape[0], f))
    np.add.at(b, coo.row, (1 + coo.data)[:, None] * Yc)
    return np.linalg.solve(A, b[:, :, None])[:, :, 0]


def als(R, f=32, reg=20.0, alpha=10.0, iters=10, seed=0):
    """Implicit ALS: users then items, each exact, confidence 1 + alpha per rating."""
    C = R.tocsr().astype(float)
    C.data = alpha * C.data
    Ct = C.T.tocsr()
    rng = np.random.default_rng(seed)
    X, Y = rng.normal(0, 0.01, (R.shape[0], f)), rng.normal(0, 0.01, (R.shape[1], f))
    for _ in range(iters):
        X = half_step(Y, C, reg)
        Y = half_step(X, Ct, reg)
    return X, Y


def histories(frame, n_users):
    """Each user's rated items in time order, as an object array of arrays."""
    out = np.empty(n_users, dtype=object)
    out[:] = [np.array([], dtype=np.int64)] * n_users
    for u, items in frame.groupby("user").item:
        out[u] = items.to_numpy()
    return out


def padded(items, pad):
    h = items[-H:][::-1]  # the most recent first
    return np.pad(h, (0, H - len(h)), constant_values=pad)


class Towers(nn.Module):
    """Chapter 15's towers: a user tower over the last H rated movies, an item tower
    over the movie's id and genres."""

    def __init__(self, n_items, genre, d=32, h=64):
        super().__init__()
        self.pad, self.genre = n_items, torch.tensor(genre)
        self.history = nn.Embedding(n_items + 1, d, padding_idx=n_items)
        self.user = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, d))
        self.ids = nn.Embedding(n_items, d)
        self.item = nn.Sequential(nn.Linear(d + genre.shape[1], h), nn.ReLU(),
                                  nn.Linear(h, d))

    def users(self, hist):
        mask = (hist != self.pad).float()[..., None]
        mean = (self.history(hist) * mask).sum(1) / mask.sum(1).clamp(min=1)
        return F.normalize(self.user(mean), dim=1)

    def items(self, i):
        return F.normalize(self.item(torch.cat([self.ids(i), self.genre[i]], 1)), dim=1)


TAU = 0.05


def towers(train, n_items, genre, epochs=5, batch=512, seed=0):
    """Two towers trained with in-batch negatives and the logQ correction."""
    hist, target = [], []
    for items in train.groupby("user").item.apply(np.array):
        for t in range(1, len(items)):
            hist.append(padded(items[:t], n_items))
            target.append(items[t])
    X, Y = torch.tensor(np.stack(hist)), torch.tensor(target)
    count = np.bincount(target, minlength=n_items)
    logq = torch.tensor(np.log(np.maximum(count, 1) / count.sum()), dtype=torch.float32)
    torch.manual_seed(seed)
    model = Towers(n_items, genre)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for b in np.array_split(rng.permutation(len(Y)), len(Y) // batch):
            logits = model.users(X[b]) @ model.items(Y[b]).T / TAU - logq[Y[b]][None, :]
            loss = F.cross_entropy(logits, torch.arange(len(b)))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def tower_scores(model, hist, n_items):
    """Every user's score for every item, from their history."""
    with torch.no_grad():
        h = torch.tensor(np.stack([padded(x, n_items) for x in hist]))
        return (model.users(h) @ model.items(torch.arange(n_items)).T).numpy()


def top_k(scores, seen, k):
    """Each row's k best items, the items it has already rated excluded."""
    s = np.array(scores, dtype=float)
    for r, items in enumerate(seen):
        s[r, items] = -np.inf
    return np.argsort(-s, axis=1, kind="stable")[:, :k]


def ridge_step(Y, rows, cols, values, n, reg):
    """Explicit MF's half step: each row's ridge regression of its values on Y, over the
    pairs it has only."""
    f = Y.shape[1]
    A = np.broadcast_to(reg * np.eye(f), (n, f, f)).copy()
    np.add.at(A, rows, Y[cols][:, :, None] * Y[cols][:, None, :])
    b = np.zeros((n, f))
    np.add.at(b, rows, values[:, None] * Y[cols])
    return np.linalg.solve(A, b[:, :, None])[:, :, 0]


def explicit(frame, n_users, n_items, f=16, reg=10.0, iters=10, seed=0):
    """Ratings as mean + user bias + item bias + factors, fitted on the rated pairs."""
    u, i, r = frame.user.to_numpy(), frame.item.to_numpy(), frame.rating.to_numpy()
    mu = r.mean()
    bi = np.bincount(i, r - mu, n_items) / (np.bincount(i, minlength=n_items) + 25)
    bu = np.bincount(u, r - mu - bi[i], n_users)
    bu /= np.bincount(u, minlength=n_users) + 10
    res = r - mu - bu[u] - bi[i]
    rng = np.random.default_rng(seed)
    X, Y = rng.normal(0, 0.1, (n_users, f)), rng.normal(0, 0.1, (n_items, f))
    for _ in range(iters):
        X = ridge_step(Y, u, i, res, n_users, reg)
        Y = ridge_step(X, i, u, res, n_items, reg)
    return {"mu": np.array(mu), "bu": bu, "bi": bi, "Xe": X, "Ye": Y}


def predicted_rating(p, users, items):
    """Explicit MF's rating of items (n, k) for users (n,), clipped to the scale."""
    dot = np.einsum("uf,ukf->uk", p["Xe"][users], p["Ye"][items])
    return np.clip(p["mu"] + p["bu"][users][:, None] + p["bi"][items] + dot, 0.5, 5.0)


def _fit(name):
    """The cached runs: the candidate models on the training data ('train'), on the
    training and validation data ('leak'), and the simulator's truth on everything."""
    import sys as _sys

    from lab.runcache import atomic_save, cache_dir
    kind = name.rsplit("-", 2)[-2]
    r = ratings()
    n_users, n_items = r.user.nunique(), r.item.nunique()
    train, valid, _ = split(r)
    if kind == "truth":
        X, Y = als(matrix(r, n_users, n_items))
        out = {"X": X, "Y": Y, **explicit(r, n_users, n_items)}
    else:
        fit = train if kind == "train" else pd.concat([train, valid]).sort_values(
            ["user", "ts", "item"], kind="stable")
        X, Y = als(matrix(fit, n_users, n_items))
        tw = towers(fit, n_items, genres(r)[0])
        out = {"X": X, "Y": Y, "towers": tw.state_dict()}
    atomic_save(out, cache_dir() / f"{name}.pt")
    _sys.stdout.write(f"{name} done\n")


def fitted(kind):
    """'train', 'leak' or 'truth', trained once and cached in .lab-cache."""
    import sys as _sys

    from lab.runcache import cache_dir, cached_run, fingerprint
    code = Path(__file__).read_text(encoding="utf8")
    name = f"pml-movies-{kind}-" + fingerprint(code, (DATA / "ratings.csv"))
    cached_run(name, [_sys.executable, str(Path(__file__).resolve()), "--fit", name],
               outputs=(".pt",))
    out = torch.load(cache_dir() / f"{name}.pt", weights_only=False)
    return {k: (v.numpy() if isinstance(v, torch.Tensor) and k != "towers" else v)
            for k, v in out.items()}


def tower_model(state, n_items, genre):
    model = Towers(n_items, genre)
    model.load_state_dict(state)
    return model.eval()


if __name__ == "__main__":
    import sys as _sys

    if _sys.argv[1:2] == ["--fit"]:
        _fit(_sys.argv[2])
