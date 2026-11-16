"""The substitution shop of chapter 28, on lab.recsim's generated world. An item is out
of stock; the shop offers K substitutes in a row; a shopper looks at slot k with chapter
16's examination 1/(k+1) and takes the first one they look at and want. Only the
simulator knows why a shopper takes a substitute (accept_prob); the shop knows its logs,
the catalogue and the towers it trains on the views."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.recsim import CATEGORIES, examination, make_recsim

WORLD = make_recsim(seed=0)  # generated: 5,000 users, 2,000 items, 120 days
LOG = WORLD.log()
N, K, CUT = WORLD.n_items, 3, 90  # items, substitutes offered, first day after training
PRICE, CAT, LAUNCH = WORLD.price, WORLD.category, WORLD.launch
EXAM = examination(np.arange(K))  # 1, 1/2, 1/3: measured by chapter 16's swaps
_V = WORLD.item_vec / np.linalg.norm(WORLD.item_vec, axis=1, keepdims=True)


def accept_prob(users, wanted, offered, day):
    """The truth: the chance a shopper who looks at offered (n, k) takes it instead of
    wanted (n,): their taste for it, how well known it is, its likeness to the wanted
    item, and the price gap, a dearer substitute hurting five times a cheaper one."""
    aff = WORLD.affinity(users, offered, day)
    known = WORLD.item_bias[offered] - WORLD.item_bias.mean()
    sim = np.einsum("nd,nkd->nk", _V[wanted], _V[offered])
    r = np.log(PRICE[offered] / PRICE[wanted][:, None])
    gap = 2.5 * np.maximum(r, 0) + 0.5 * np.maximum(-r, 0)
    return 1 / (1 + np.exp(-(-2.5 + aff + 0.5 * known + 2.0 * (sim - 0.83) - gap)))


def take_rate(users, wanted, slates, day):
    """Expected share of events in which the shopper takes one of the slate's items."""
    p = accept_prob(users, wanted, slates, day) * EXAM
    return 1 - np.prod(1 - p, axis=1)


def recovered(users, wanted, slates, day):
    """Expected share of the wanted item's price recovered: each slot's chance of being
    the one taken times its price over the wanted item's."""
    p = accept_prob(users, wanted, slates, day) * EXAM
    first = p * np.cumprod(np.c_[np.ones(len(p)), 1 - p[:, :-1]], axis=1)
    return (first * PRICE[slates] / PRICE[wanted][:, None]).sum(axis=1)


def best(users, wanted, day, n=3):
    """The simulator's n best substitutes for each event, among all launched items of
    the category, as sets."""
    out = []
    for u, w, d in zip(users, wanted, day, strict=True):
        ok = np.flatnonzero((CAT == CAT[w]) & (LAUNCH <= d) & (np.arange(N) != w))
        p = accept_prob(np.array([u]), np.array([w]), ok[None, :], np.array([d]))[0]
        out.append(set(ok[np.argsort(-p, kind="stable")[:n]]))
    return out


def events(n, first, last, seed):
    """n out-of-stock events on days [first, last): the shopper, the item, the day.
    Shoppers want what the log says they view."""
    rows = LOG[(LOG.day >= first) & (LOG.day < last)]
    pick = rows.iloc[np.random.default_rng(seed).integers(0, len(rows), n)]
    return pick.user.to_numpy(), pick.item.to_numpy(), pick.day.to_numpy()


def old_rule(wanted, day):
    """Today's rule: the K launched items of the wanted item's category nearest in
    price."""
    lp, out = np.log(PRICE), np.empty((len(wanted), K), dtype=int)
    for r, (w, d) in enumerate(zip(wanted, day, strict=True)):
        ok = np.flatnonzero((CAT == CAT[w]) & (LAUNCH <= d) & (np.arange(N) != w))
        out[r] = ok[np.argsort(np.abs(lp[ok] - lp[w]), kind="stable")[:K]]
    return out


def show(users, wanted, slates, day, seed):
    """What the shop sees: each slot looked at or not, and the slot taken, -1 if
    none."""
    rng = np.random.default_rng(seed)
    looked = rng.random(slates.shape) < EXAM
    want = looked & (rng.random(slates.shape) < accept_prob(users, wanted, slates, day))
    return looked, np.where(want.any(axis=1), want.argmax(axis=1), -1)


# ---- the towers of chapter 15, trained on the views before CUT ------------------
H, D, TAU = 20, 32, 0.05
TRAIN = LOG[LOG.day < CUT]
SEEN = np.bincount(TRAIN.item, minlength=N)  # training views of each item
KNOWN = SEEN > 0  # the items the index holds; the others have no vector
HISTORY = {u: g.to_numpy()[-H:][::-1] for u, g in TRAIN.groupby("user").item}
_lp = np.log(PRICE)
_cat = torch.tensor(np.append(CAT, 0))
_num = torch.tensor(np.c_[(_lp - _lp.mean()) / _lp.std(), LAUNCH / WORLD.days],
                    dtype=torch.float32)


def padded(items):
    return np.pad(items[:H], (0, H - len(items[:H])), constant_values=N)


class Towers(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        c = len(CATEGORIES)
        self.history = nn.Embedding(N + 1, D, padding_idx=N)
        self.user = nn.Sequential(nn.Linear(D + c, h), nn.ReLU(), nn.Linear(h, D))
        self.ids, self.category = nn.Embedding(N, D), nn.Embedding(c, 8)
        self.item = nn.Sequential(nn.Linear(D + 8 + 2, h), nn.ReLU(), nn.Linear(h, D))

    def users(self, hist):
        mask = (hist != N).float()[..., None]
        n = mask.sum(1).clamp(min=1)
        mean = (self.history(hist) * mask).sum(1) / n
        share = (F.one_hot(_cat[hist], len(CATEGORIES)) * mask).sum(1) / n
        return F.normalize(self.user(torch.cat([mean, share], 1)), dim=1)

    def items(self, i):
        x = torch.cat([self.ids(i), self.category(_cat[i]), _num[i]], 1)
        return F.normalize(self.item(x), dim=1)


def train_towers(epochs=5, seed=0):
    """In-batch softmax with chapter 15's logQ correction; returns item and user vectors
    as arrays (items the index does not hold get NaN rows)."""
    torch.manual_seed(seed)
    hist, target = [], []
    for items in TRAIN.groupby("user").item.apply(np.array):
        for t in range(1, len(items)):
            hist.append(padded(items[:t][::-1]))
            target.append(items[t])
    X, Y = torch.tensor(np.stack(hist)), torch.tensor(np.array(target))
    logq = torch.log(torch.tensor(SEEN / SEEN.sum(), dtype=torch.float32) + 1e-9)
    model, rng = Towers(), np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(epochs):
        for b in np.array_split(rng.permutation(len(Y)), len(Y) // 512):
            logits = model.users(X[b]) @ model.items(Y[b]).T / TAU - logq[Y[b]]
            loss = F.cross_entropy(logits, torch.arange(len(b)))
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        item = model.items(torch.arange(N)).numpy()
        users = {u: model.users(torch.tensor(padded(h))[None])[0].numpy()
                 for u, h in HISTORY.items()}
    item[~KNOWN] = np.nan
    return item, users


ITEM, USER = train_towers()
INDEX = np.flatnonzero(KNOWN)  # what candidate generation searches


def candidates(wanted, day, n=50):
    """The n launched indexed items of the wanted item's category most like it by the
    item tower (a substitute must be of the same category). A wanted item the index
    does not hold raises KeyError."""
    out = np.empty((len(wanted), n), dtype=int)
    for r, (w, d) in enumerate(zip(wanted, day, strict=True)):
        if not KNOWN[w]:
            raise KeyError(f"item {w} has no vector")
        pool = INDEX[(LAUNCH[INDEX] <= d) & (INDEX != w) & (CAT[INDEX] == CAT[w])]
        out[r] = pool[np.argsort(-(ITEM[pool] @ ITEM[w]), kind="stable")[:n]]
    return out


# ---- the ranker: features of (shopper, wanted, offered) -------------------------
def features(users, wanted, offered):
    """Per pair: tower likeness, shopper's tower score, log price ratio, its size, log
    training views. offered is (n, k); the result is (n, k, 5). A shopper
    with no history gets a zero vector."""
    zero = np.zeros(D, dtype=np.float32)
    u = np.stack([USER.get(x, zero) for x in users])
    like = np.einsum("nd,nkd->nk", ITEM[wanted], ITEM[offered])
    score = np.einsum("nd,nkd->nk", u, ITEM[offered])
    ratio = np.log(PRICE[offered] / PRICE[wanted][:, None])
    pop = np.log1p(SEEN[offered]).astype(float)
    x = np.stack([like, score, ratio, np.abs(ratio), pop], axis=-1)
    return np.nan_to_num(x)  # an item the index does not hold: likeness and score 0


class Ranker(nn.Module):
    def __init__(self, h=32):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(5, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1)


def fit_ranker(x, y, exam=None, epochs=30, seed=0):
    """Logistic fit of P(take) = exam * sigmoid(f(x)) when exam is given (chapter 16's
    examination model), else of P(y) = sigmoid(f(x))."""
    torch.manual_seed(seed)
    x, y = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    e = torch.ones_like(y) if exam is None else torch.tensor(exam, dtype=torch.float32)
    model, rng = Ranker(), np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(epochs):
        for b in np.array_split(rng.permutation(len(y)), max(1, len(y) // 1024)):
            p = (e[b] * torch.sigmoid(model(x[b]))).clamp(1e-6, 1 - 1e-6)
            loss = F.binary_cross_entropy(p, y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def rank(model, users, wanted, cands):
    """Each row's K best candidates by the ranker, best first."""
    with torch.no_grad():
        s = model(torch.tensor(features(users, wanted, cands), dtype=torch.float32))
    best = np.argsort(-s.numpy(), axis=1, kind="stable")[:, :K]
    return np.take_along_axis(cands, best, axis=1)


def logged(n=40_000, explore=0.1, seed=7):
    """The shop's log before CUT: the old rule's slates, and on a tenth of events three
    random items of the category, a standing exploration; which events explored, and
    the slot taken in each."""
    users, wanted, day = events(n, 0, CUT, seed)
    slates = old_rule(wanted, day)
    rng = np.random.default_rng(seed + 1)
    explored = rng.random(n) < explore
    for r in np.flatnonzero(explored):
        ok = np.flatnonzero((CAT == CAT[wanted[r]]) & (LAUNCH <= day[r])
                            & (np.arange(N) != wanted[r]))
        slates[r] = rng.choice(ok, K, replace=False)
    _, taken = show(users, wanted, slates, day, seed + 2)
    return users, wanted, day, slates, explored, taken


def training_set():
    """The logged slots reached, their features, labels and examination."""
    users, wanted, day, slates, _, taken = logged()
    reached = np.arange(K)[None, :] <= np.where(taken >= 0, taken, K - 1)[:, None]
    label = np.arange(K)[None, :] == taken[:, None]
    x = features(users, wanted, slates)
    exam = np.broadcast_to(EXAM, slates.shape)
    return x[reached], label[reached].astype(float), exam[reached]


def train_ranker():
    x, y, exam = training_set()
    return fit_ranker(x, y, exam)
