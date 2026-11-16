import numpy as np
from lab.shopworld import CATEGORIES, DEVICES, make_world

MATURE = 30
GRID = np.round(np.arange(0.04, 0.61, 0.02), 2)


def shop(migrate=2.0, winter=0.8, seed=0):
    """Two years of the shop, fraud moving to the app from day 180 (as before); and
    each December, a share `winter` of the frauds come from phones."""
    o = make_world(seed=seed, days=730, knobs={"drift": 0}).orders.copy()
    day, rng = o.day.to_numpy(), np.random.default_rng(seed)
    share = np.clip(migrate * (day - 180) / 365, 0, 1)
    move = (o.is_fraud == 1).to_numpy() & (o.device != "app").to_numpy()
    o.loc[move & (rng.random(len(o)) < share), "device"] = "app"
    december = (o.is_fraud == 1).to_numpy() & (day % 365 >= 334)
    o.loc[december & (rng.random(len(o)) < winter), "device"] = "mobile"
    return o, day


def design(o, day):
    """The logistic model's columns: logs of the amount and the ages, the flags, one
    column per device and category, and a December flag with two interactions."""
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
    for j in range(1, 5):  # standardise the four numbers on the first 90 days
        Z[:, j] = (Z[:, j] - Z[first, j].mean()) / Z[first, j].std()
    return Z, list(c)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sgd(w, Z, y, lr, decay, rng, batch=256, anchor=None):
    """One pass of minibatch SGD on the logistic loss with an L2 decay. `anchor`, a
    pair (w*, s), adds the penalty s (w - w*)^2 / 2, taken as an exact step."""
    for b in np.array_split(rng.permutation(len(y)), max(1, len(y) // batch)):
        g = Z[b].T @ (sigmoid(Z[b] @ w) - y[b]) / len(b) + decay * w
        w = w - lr * g
        if anchor is not None:
            w = anchor[0] + (w - anchor[0]) / (1 + lr * anchor[1])
    return w


def cost(o, block, rows):
    """Chapter 1's cost per 1,000 orders."""
    y, amount = o.is_fraud.to_numpy()[rows], o.amount.to_numpy()[rows]
    return (25 * (block & (y == 0)).sum()
            + ((amount + 15) * (~block & (y == 1))).sum()) * 1000 / rows.sum()


def online(o, day, Z, lr=1.0, decay=0.001, extra=None, anchor=None, seed=0):
    """Fit by gradient descent on days 0-119 (labels known on day 150) and choose the
    threshold there; then each day from 120 score the day's orders and take one pass
    of SGD over the orders of 30 days before, with the chargebacks known by then.
    `extra(d)` may add rows to day d's pass, `anchor(d)` give its anchor. Returns
    scores, the threshold and the weights at the end of each day."""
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
    """The diagonal of the Fisher information of the logistic model at w, on rows Z:
    the mean over rows of p (1 - p) x_j^2."""
    p = sigmoid(Z @ w)
    return (Z ** 2 * (p * (1 - p))[:, None]).mean(axis=0)


o, day = shop()
Z, names = design(o, day)
_, _, hist = online(o, day, Z)
anchor = hist[394]  # the weights once the first December has been learnt
F = fisher(anchor, Z[(day >= 334) & (day <= 364)])
top = np.argsort(F)[::-1][:5]
print("largest Fisher terms on the first December:")
print("  " + ", ".join(f"{names[j]} {F[j]:.3f}" for j in top))
app, desktop = names.index("device_app"), names.index("device_desktop")
print("strength  second December  days 395-544  app minus desktop on day 545")
for strength in (0, 10, 100, 1000):
    score, t, h = online(o, day, Z, anchor=lambda d, s=strength: (
        (anchor, s * F) if d > 394 and s else None))
    dec, moving = day >= 699, (day >= 395) & (day <= 544)
    print(f"{strength:8d}  {cost(o, score[dec] >= t, dec):15.0f}  "
          f"{cost(o, score[moving] >= t, moving):12.0f}  "
          f"{h[545][app] - h[545][desktop]:28.2f}")
