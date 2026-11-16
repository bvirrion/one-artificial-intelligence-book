"""Shared pieces of chapter 9's exercises, problem and figures: the retrained model
of steps s02 and s11, and the online logistic model of steps s06 and s09."""
import functools

import lightgbm as lgb
import numpy as np
from lab.shopworld import CATEGORIES, DEVICES, features, make_world

params = dict(n_estimators=40, num_leaves=15, max_bin=63, learning_rate=0.1, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
MATURE, WINDOW = 30, 90
GRID = np.round(np.arange(0.04, 0.61, 0.02), 2)


def cost(o, block, rows, labels=None):
    """Chapter 1's cost per 1,000 orders: $25 a good order blocked, amount + $15 a
    fraud passed. `block` is for the rows; the labels are the truth unless given."""
    y = o.is_fraud.to_numpy()[rows] if labels is None else labels
    amount = o.amount.to_numpy()[rows]
    return (25 * (block & (y == 0)).sum()
            + ((amount + 15) * (~block & (y == 1))).sum()) * 1000 / rows.sum()


def cost_total(o, block, rows):
    """The same cost in dollars, not per 1,000 orders."""
    return cost(o, block, rows) * rows.sum() / 1000


@functools.lru_cache(maxsize=4)
def shop(migrate=2.0, drift=0.0, seed=0):
    """Step s01's two years, fraud moving to the app from day 180. Cached."""
    o = make_world(seed=seed, days=730, knobs={"drift": drift}).orders.copy()
    day, rng = o.day.to_numpy(), np.random.default_rng(seed)
    share = np.clip(migrate * (day - 180) / 365, 0, 1)
    move = (o.is_fraud == 1).to_numpy() & (o.device != "app").to_numpy()
    o.loc[move & (rng.random(len(o)) < share), "device"] = "app"
    return o, features(o), day


def fit(o, X, day, r, window=WINDOW, mature=MATURE):
    """Step s02's model retrained on day r. Returns a function of rows: block."""
    rows = (day >= r - mature - window) & (day < r - mature)
    known = ((o.chargeback == 1) & (o.label_day < r)).to_numpy().astype(int)
    model = lgb.LGBMClassifier(**params).fit(X[rows], known[rows])
    last = (day >= r - mature - 30) & (day < r - mature)
    p = model.predict_proba(X[last])[:, 1]
    t = min(GRID, key=lambda t: cost(o, p >= t, last, known[last]))
    return lambda rows: model.predict_proba(X[rows])[:, 1] >= t


def run(o, X, day, every, first=300, last=419, **kw):
    """Step s02: the blocks of days first to last, retrained every `every` days."""
    block, fits = np.zeros(len(o), bool), 0
    for r in range(first, last + 1, every or last + 1 - first):
        rows = (day >= r) & (day < min(r + (every or last + 1 - first), last + 1))
        block[rows] = fit(o, X, day, r, **kw)(rows)
        fits += 1
    return block, fits


def rate(blocked, orders, e):
    """The share of orders blocked over the seven days ending on day e."""
    return sum(blocked[e - k] for k in range(7)) / sum(orders[e - k] for k in range(7))


def triggered(o, X, day, first=300, last=539, z=3.0):
    """Step s11: retrain when the week's block rate leaves z standard deviations."""
    block, live, fits = np.zeros(len(o), bool), first, 1
    model, blocked, orders = fit(o, X, day, first), {}, {}
    for d in range(first, last + 1):
        rows = day == d
        block[rows] = model(rows)
        blocked[d], orders[d] = block[rows].sum(), rows.sum()
        if d >= live + 34:
            ref = [rate(blocked, orders, e) for e in range(live + 6, live + 28)]
            if abs(rate(blocked, orders, d) - np.mean(ref)) > z * np.std(ref, ddof=1):
                model, live, fits = fit(o, X, day, d + 1), d + 1, fits + 1
    return block, fits


@functools.lru_cache(maxsize=2)
def winter_shop(migrate=2.0, winter=0.8, seed=0):
    """Step s06's shop: fraud moving to the app, and each December a share `winter`
    of the frauds from phones. Returns orders, days, design matrix, column names."""
    o = make_world(seed=seed, days=730, knobs={"drift": 0}).orders.copy()
    day, rng = o.day.to_numpy(), np.random.default_rng(seed)
    share = np.clip(migrate * (day - 180) / 365, 0, 1)
    move = (o.is_fraud == 1).to_numpy() & (o.device != "app").to_numpy()
    o.loc[move & (rng.random(len(o)) < share), "device"] = "app"
    december = (o.is_fraud == 1).to_numpy() & (day % 365 >= 334)
    o.loc[december & (rng.random(len(o)) < winter), "device"] = "mobile"
    return (o, day, *design(o, day))


def design(o, day):
    """Step s06's columns of the logistic model."""
    dec = ((day % 365) >= 334).astype(float)
    c = {"bias": np.ones(len(o)), "log_amount": np.log1p(o.amount),
         "log_account_age": np.log1p(o.account_age_days.clip(lower=0)),
         "log_card_age": np.log1p(o.card_age_days.clip(lower=0)),
         "n_items": o.n_items, "new_device": o.new_device,
         "mismatch": o.ship_bill_mismatch, "coupon": o.coupon,
         "night": o.hour_local < 6, "region_B": o.region == "B"}
    c |= {f"device_{v}": o.device == v for v in DEVICES}
    c |= {f"category_{v}": o.category == v for v in CATEGORIES}
    c |= {"december": dec, "december_mismatch": dec * o.ship_bill_mismatch,
          "december_mobile": dec * (o.device == "mobile")}
    Z = np.column_stack([np.asarray(v, float) for v in c.values()])
    first = day < 90
    for j in range(1, 5):
        Z[:, j] = (Z[:, j] - Z[first, j].mean()) / Z[first, j].std()
    return Z, list(c)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sgd(w, Z, y, lr, decay, rng, batch=256, anchor=None):
    """Step s09's minibatch pass, with the exact step of the anchor's penalty."""
    for b in np.array_split(rng.permutation(len(y)), max(1, len(y) // batch)):
        g = Z[b].T @ (sigmoid(Z[b] @ w) - y[b]) / len(b) + decay * w
        w = w - lr * g
        if anchor is not None:
            w = anchor[0] + (w - anchor[0]) / (1 + lr * anchor[1])
    return w


def online(o, day, Z, lr=1.0, decay=0.001, extra=None, anchor=None, seed=0):
    """Step s06's online model: scores, threshold, the weights after each day."""
    rng = np.random.default_rng(seed)
    cb, label_day = (o.chargeback == 1).to_numpy(), o.label_day.to_numpy()
    rows = np.flatnonzero(day < 120)
    known = (cb & (label_day < 150))[rows].astype(float)
    w = np.zeros(Z.shape[1])
    for _ in range(300):
        w -= Z[rows].T @ (sigmoid(Z[rows] @ w) - known) / len(rows) + 1e-5 * w
    last = rows[day[rows] >= 90]
    t = min(GRID, key=lambda t: cost(o, sigmoid(Z[last] @ w) >= t, last))
    score, history = np.zeros(len(o)), {}
    for d in range(120, 730):
        now = np.flatnonzero(day == d)
        score[now] = sigmoid(Z[now] @ w)
        learn = np.flatnonzero(day == d - MATURE)
        if extra is not None:
            learn = np.r_[learn, extra(d)]
        y = (cb & (label_day < d))[learn].astype(float)
        w = sgd(w, Z[learn], y, lr, decay, rng, anchor=anchor(d) if anchor else None)
        history[d] = w.copy()
    return score, t, history


def fisher(w, Z):
    """Step s09: the diagonal of the Fisher information of the logistic model."""
    p = sigmoid(Z @ w)
    return (Z ** 2 * (p * (1 - p))[:, None]).mean(axis=0)
