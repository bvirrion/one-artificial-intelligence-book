"""Sequence models for recommendation on the generated shop (chapter 17)."""
import numpy as np
import scipy.sparse as sp
import torch
from lab.rankmetrics import ndcg_at_k
from lab.recsim import make_recsim
from scipy.sparse.linalg import svds
from seqrec import LENGTH, sessions, trained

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


def attention(model, hist):
    """Each block's attention from the last position to every position, by head mean."""
    seen = []
    hooks = [b.attention.register_forward_hook(lambda m, i, o: seen.append((m, i[0])))
             for b in model.blocks]
    with torch.no_grad():
        model(vocab.encode(hist))
        rows = []
        for m, x in seen:
            q, k = m.split(m.query(x))[:, :, -1:], m.split(m.key(x))
            w = (q @ k.transpose(-2, -1) / m.head_d ** 0.5).softmax(-1)
            rows.append(w[:, :, 0].mean(1).numpy())
    for h in hooks:
        h.remove()
    return rows  # one (sessions, positions) array per block


last = history[:, -1]
kinds = {"series": world.series_next[last] == held,
         "complement": world.complement[last] == held,
         "taste": (world.series_next[last] != held) & (world.complement[last] != held)
         & (last != held)}
print("attention from the last position, by how far back (0 = the last item)")
print("next item is  n  block " + " ".join(f"{k:>5d}" for k in range(LENGTH - 1)))
for name, rows in kinds.items():
    for b, a in enumerate(attention(model, history[rows])):
        lags = a.mean(axis=0)[::-1]
        cells = " ".join(f"{w:5.2f}" for w in lags)
        print(f"{name:10s} {rows.sum():4d} {b + 1:4d}  {cells}")
