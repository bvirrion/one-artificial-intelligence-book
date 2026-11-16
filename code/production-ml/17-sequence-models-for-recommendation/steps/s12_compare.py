"""Sequence models for recommendation on the generated shop (chapter 17)."""
import numpy as np
import scipy.sparse as sp
import torch
from lab.rankmetrics import ndcg_at_k
from lab.recsim import make_recsim
from scipy.sparse.linalg import svds
from seqrec import sessions, trained

world = make_recsim(seed=0)  # generated: 5,000 users, 2,000 items, 120 days
data = sessions()  # 12 items each, from lab.recsim; generated once and cached
train, test = data["train_items"], data["test_items"]  # before day 90, from day 90
known = np.isin(test, train).all(axis=1)  # False: an item never seen in training
history, held = test[known, :-1], test[known, -1]  # the 12th item from the first 11

log = world.log(days=90)  # the views before the split
R = sp.csr_matrix((np.ones(len(log)), (log.user, log.item)),
                  shape=(world.n_users, world.n_items))
_, _, VT = svds((R > 0).astype(float), k=16)  # chapter 14's factorisation
popularity = np.asarray(R.sum(axis=0)).ravel()


def mf(hist):
    """Order-blind: the session folded in as the mean of its items' factor vectors."""
    return VT.T[hist].mean(axis=1) @ VT


def judge(score, truth=None):
    """Recall at 10 and nDCG at 10 of the held-out next item."""
    truth = held if truth is None else truth
    top = np.argsort(-score, axis=1, kind="stable")[:, :10]
    hit = top == truth[:, None]
    ndcg = ndcg_at_k(hit, 10, ideal=np.ones((len(hit), 1)))  # one relevant item
    return hit.any(axis=1).mean(), ndcg.mean()


counts = np.zeros((world.n_items, world.n_items))  # what followed what in training
np.add.at(counts, (train[:, :-1].ravel(), train[:, 1:].ravel()), 1)


def transitions(hist):
    """What followed the last item in training; the best sellers break ties."""
    return counts[hist[:, -1]] + popularity / popularity.sum()


model, vocab, report = trained()  # six epochs, cached after the first run


def scores(model, hist):
    """Each history's next-item scores over the catalogue, read at its last position."""
    with torch.no_grad():
        logits = model(vocab.encode(hist))[:, -1, 1:len(vocab.items) + 1].numpy()
    out = np.full((len(hist), world.n_items), -np.inf)
    out[:, vocab.items] = logits  # items never seen in training are never recommended
    return out


last = history[:, -1]
kind = np.select([world.series_next[last] == held, world.complement[last] == held,
                  last == held], ["series", "complement", "repeat"], "taste")


def blend(c, hist, w):
    """Log counts after the last item plus w times the standardised folded-in taste."""
    f = mf(hist)
    z = (f - f.mean(axis=1, keepdims=True)) / f.std(axis=1, keepdims=True)
    return np.log(c[hist[:, -1]] + 1) + w * z


val, rest = train[-3_000:], train[:-3_000]  # the weight is chosen on held-out sessions
fit = np.zeros_like(counts)
np.add.at(fit, (rest[:, :-1].ravel(), rest[:, 1:].ravel()), 1)
w = max((0.02, 0.05, 0.1, 0.2, 0.5),
        key=lambda w: judge(blend(fit, val[:, :-1], w), val[:, -1])[0])
models = {"factorisation": mf(history), "transitions": transitions(history),
          f"blend, w = {w}": blend(counts, history, w),
          "transformer": scores(model, history)}
print("next item   sessions " + " ".join(f"{m:>13s}" for m in models))
for k in ("series", "complement", "repeat", "taste"):
    rows = kind == k
    print(f"{k:11s} {rows.sum():8d} "
          + " ".join(f"{judge(s[rows], held[rows])[0]:13.4f}" for s in models.values()))
overall = " ".join(f"{judge(s)[0]:13.4f}" for s in models.values())
print(f"{'all':11s} {len(held):8d} {overall}")
