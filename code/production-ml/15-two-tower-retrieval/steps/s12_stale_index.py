"""Two-tower retrieval on the generated shop's catalogue (chapter 15)."""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.rankmetrics import bootstrap, recall_at_k
from lab.recsim import CATEGORIES, make_recsim
from lab.retrieval import HNSWIndex

torch.manual_seed(0)
world = make_recsim(seed=0)  # generated: 5,000 users, 2,000 items, 120 days
log = world.log()
N, PAD, H = world.n_items, world.n_items, 20  # items, the padding id, history length


def leave_last_out(log):
    """Chapter 14's split: each user's last view, if of an item new to them, is the test."""
    last = log.groupby("user").tail(1)
    train = log.drop(last.index)
    seen, trained = set(zip(train.user, train.item, strict=True)), set(train.user)
    keep = [(u, i) not in seen and u in trained for u, i in zip(last.user, last.item, strict=True)]
    return train, last[keep]


def padded(items):
    """The last H items, the most recent first, padded with PAD to length H."""
    h = items[-H:][::-1]
    return np.pad(h, (0, H - len(h)), constant_values=PAD)


def examples(train):
    """One example per training view of an item new to the user: the views before it, and it."""
    hist, target = [], []
    for items in train.groupby("user").item.apply(np.array):
        for t in range(1, len(items)):
            if items[t] not in items[:t]:
                hist.append(padded(items[:t]))
                target.append(items[t])
    return torch.tensor(np.stack(hist)), torch.tensor(target)


train, test = leave_last_out(log)
history = train.groupby("user").item.apply(np.array)  # each user's training views, in time order
users, held = test.user.to_numpy(), test.item.to_numpy()
test_hist = torch.tensor(np.stack([padded(history[u]) for u in users]))
X, Y = examples(train)
count = np.bincount(Y.numpy(), minlength=N)  # each item's training positives

meta = world.items()  # what the shop knows of an item: category, price, launch day
C = len(CATEGORIES)
category = torch.tensor(np.append(meta.category.cat.codes, 0))  # PAD gets 0, always masked
lp = np.log(meta.price.to_numpy())
numeric = torch.tensor(np.c_[(lp - lp.mean()) / lp.std(), meta.launch_day / world.days],
                       dtype=torch.float32)


class Towers(nn.Module):
    """A user tower over the user's last H views and an item tower over its id and features."""

    def __init__(self, d=32, h=64):
        super().__init__()
        self.history = nn.Embedding(N + 1, d, padding_idx=PAD)
        self.user = nn.Sequential(nn.Linear(d + C, h), nn.ReLU(), nn.Linear(h, d))
        self.ids = nn.Embedding(N, d)
        self.category = nn.Embedding(C, 8)
        self.item = nn.Sequential(nn.Linear(d + 8 + 2, h), nn.ReLU(), nn.Linear(h, d))

    def users(self, hist):
        mask = (hist != PAD).float()[..., None]
        n = mask.sum(1).clamp(min=1)
        mean = (self.history(hist) * mask).sum(1) / n  # the mean of the viewed items' vectors
        share = (F.one_hot(category[hist], C) * mask).sum(1) / n  # the categories viewed
        return F.normalize(self.user(torch.cat([mean, share], 1)), dim=1)

    def items(self, i):
        x = torch.cat([self.ids(i), self.category(category[i]), numeric[i]], 1)
        return F.normalize(self.item(x), dim=1)


TAU = 0.05  # the temperature: cosines in [-1, 1] become logits in [-20, 20]


def full_softmax(model, hist, y):
    """Cross-entropy over the whole catalogue: every item is a negative of every example."""
    logits = model.users(hist) @ model.items(torch.arange(N)).T / TAU
    return F.cross_entropy(logits, y)


def fit(loss, epochs=5, batch=512, seed=0, verbose=False, **config):
    torch.manual_seed(seed)
    model = Towers(**config)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        total = 0.0
        for b in np.array_split(rng.permutation(len(Y)), len(Y) // batch):
            value = loss(model, X[b], Y[b])
            opt.zero_grad()
            value.backward()
            opt.step()
            total += value.item() * len(b)
        if verbose:
            print(f"  epoch {epoch + 1}: loss {total / len(Y):.3f}")
    return model.eval()  # scoring from here on


def scores(model):
    """Every test user's dot product with every item."""
    with torch.no_grad():
        return (model.users(test_hist) @ model.items(torch.arange(N)).T).numpy()


def top_k(s, k=50):
    """Each test user's k best-scored items, the items they viewed in training excluded."""
    s = np.array(s, dtype=float)
    for r, u in enumerate(users):
        s[r, history[u]] = -np.inf
    return np.argsort(-s, axis=1, kind="stable")[:, :k]


def report(name, top):
    mean, low, high = bootstrap(recall_at_k(top, held, 50))
    print(f"  {name:14s} recall at 50 {mean:.4f} [{low:.4f}, {high:.4f}]")


def in_batch(model, hist, y):
    """Each example's positive against the other positives of its batch."""
    logits = model.users(hist) @ model.items(y).T / TAU
    return F.cross_entropy(logits, torch.arange(len(y)))


rank = np.empty(N, dtype=int)
rank[np.argsort(-count, kind="stable")] = np.arange(N)
decile = rank // (N // 10)  # 0 for the 200 items with the most training positives


def by_decile(top):
    hit = recall_at_k(top, held, 50)
    return [hit.mean()] + [hit[decile[held] == d].mean() for d in range(10)]


def negatives(batch=512, seed=0):
    """How often each item is a negative in one epoch of in-batch training, and how often
    a row's 'negative' is its own positive item, met again in the batch."""
    rng = np.random.default_rng(seed)
    neg, own = np.zeros(N), 0
    for b in np.array_split(rng.permutation(len(Y)), len(Y) // batch):
        c = np.bincount(Y[b].numpy(), minlength=N)
        neg += c * (len(b) - 1)  # each positive is a negative of every other row
        own += (c * (c - 1)).sum()
    return neg, own


def slope(a, b):
    """The slope, against log q, of each item's mean logit under a minus under b."""
    d = (a - b).mean(axis=0) / TAU
    ok = count > 0
    return np.polyfit(np.log(count[ok] / count.sum()), d[ok], 1)[0]


LOGQ = torch.tensor(np.log(np.maximum(count, 1) / count.sum()), dtype=torch.float32)


def in_batch_logq(model, hist, y):
    """In-batch negatives, each logit lowered by the log of its item's sampling probability."""
    logits = model.users(hist) @ model.items(y).T / TAU - LOGQ[y][None, :]
    return F.cross_entropy(logits, torch.arange(len(y)))


def vectors(model):
    """The test users' vectors and every item's, as NumPy arrays."""
    with torch.no_grad():
        return model.users(test_hist).numpy(), model.items(torch.arange(N)).numpy()


def search(index, q, k=50):
    """Each test user's k best unseen items from an index, and the milliseconds per query."""
    out = np.full((len(users), k), -1)
    start = time.perf_counter()
    for r, u in enumerate(users):
        found = index.search(q[r], k + len(history[u]))[0]
        found = found[~np.isin(found, history[u])][:k]
        out[r, :len(found)] = found
    return out, 1e3 * (time.perf_counter() - start) / len(users)


model = fit(in_batch_logq)
start = time.perf_counter()
_, V = vectors(model)
index = HNSWIndex(M=16).build(V)
offline = time.perf_counter() - start  # the item tower over every item, then the index


def request(u, k=50):
    """One request: the user tower on the user's history, then the index, then the filter."""
    start = time.perf_counter()
    with torch.no_grad():
        q = model.users(torch.tensor(padded(history[u]))[None]).numpy()[0]
    middle = time.perf_counter()
    found = index.search(q, k + len(history[u]))[0]
    found = found[~np.isin(found, history[u])][:k]
    return found, 1e3 * (middle - start), 1e3 * (time.perf_counter() - middle)


today = fit(in_batch_logq, seed=1)  # retrained overnight on the same data, another seed
q_old, _ = vectors(model)
q_new, V_new = vectors(today)
print("index built from   queries from   recall at 50")
for built, asked, idx, q in (("yesterday", "yesterday", index, q_old), ("yesterday", "today", index, q_new),
                             ("today", "today", HNSWIndex(M=16).build(V_new), q_new)):
    top, _ = search(idx, q)
    print(f"{built:18s} {asked:14s} {recall_at_k(top, held, 50).mean():12.4f}")
same = (V * V_new).sum(1).mean()
other = (V @ V.T)[np.triu_indices(N, 1)].mean()
print(f"mean cosine: an item's two vectors {same:.3f}; two items of one model {other:.3f}")
