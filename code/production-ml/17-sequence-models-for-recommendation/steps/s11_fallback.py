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


new = test[~known]  # sessions with an item first viewed from day 90 on
item = new[0][vocab.token[new[0]] < 0][0]
print(f"{len(new)} test sessions hold an item with no token, such as item {item}")

fallback, _, _ = trained(category=0.1)  # a tenth of inputs replaced by their category


def encode_or_category(hist):
    """An item's token, or its category's token when it has none."""
    tok = vocab.encode(hist)
    return torch.where(tok < 0, vocab.category(world.category[hist]), tok)


def scores_from(model, tokens):
    with torch.no_grad():
        logits = model(tokens)[:, -1, 1:len(vocab.items) + 1].numpy()
    out = np.full((len(tokens), world.n_items), -np.inf)
    out[:, vocab.items] = logits
    return out


new_hist, new_held = new[:, :-1], new[:, -1]
dropped = np.vstack([scores(model, h[vocab.token[h] >= 0][None]) for h in new_hist])
print("on the sessions with an item that has no token        recall at 10")
for name, s in (("transitions", transitions(new_hist)),
                ("transformer, items without a token dropped", dropped),
                ("fallback model, those items as their category",
                 scores_from(fallback, encode_or_category(new_hist)))):
    print(f"  {name:48s} {judge(s, new_held)[0]:.4f}")
plain, fb = judge(scores(model, history))[0], judge(scores(fallback, history))[0]
print(f"on the other test sessions: transformer {plain:.4f}, fallback model {fb:.4f}")
