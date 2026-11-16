import lightgbm as lgb
import numpy as np
from lab.shopworld import REGIONS, features, inject, make_world
from sklearn.metrics import roc_auc_score

params = dict(n_estimators=100, learning_rate=0.1, num_leaves=31, max_bin=63, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
GRID = np.round(np.arange(0.02, 0.91, 0.02), 2)
CHECKOUT = ["order_id", "day", "amount", "n_items", "new_device", "ship_bill_mismatch",
            "hour_local", "coupon", "device", "category", "region"]
AGES = ["account_age_days", "card_age_days"]
NAME = {1: "block rate", 2: "mean score in region B", 3: "matured AUC",
        4: "scoring latency p99", 5: "fraud passed"}
SHOW = {1: "{:.2%}", 2: "{:.4f}", 3: "{:.3f}", 4: "{:.1f} ms", 5: "${:,.0f}"}


def load_accounts(orders, regions=REGIONS):
    """The account service's export: each order's account and card ages, by region."""
    return orders.loc[orders.region.isin(regions), ["order_id", *AGES]]


def load_accounts_v2(orders, regions=("A",)):
    """Version 2's helper, deployed on day 300: the default was meant for a test."""
    return orders.loc[orders.region.isin(regions), ["order_id", *AGES]]


def pipeline(orders, version=1):
    """The model's inputs: the checkout columns joined to the account ages, with -1 for
    an order the join cannot find."""
    accounts = load_accounts(orders) if version == 1 else load_accounts_v2(orders)
    joined = orders[CHECKOUT].merge(accounts, on="order_id", how="left")
    return features(joined.fillna({c: -1.0 for c in AGES}))


def cost(block, y, amount):
    """Chapter 1's cost: $25 a good order blocked, amount + $15 a fraud passed."""
    return 25 * (block & (y == 0)).sum() + ((amount + 15) * (~block & (y == 1))).sum()


def deploy(knobs=None):
    """A shop with no slow drift and the given knobs, and the model trained on days
    0-179 with its threshold from days 180-209: the orders and a scoring function."""
    o = make_world(seed=0, knobs={"drift": 0, **(knobs or {})}).orders
    X, y, amount = pipeline(o), o.is_fraud.to_numpy(), o.amount.to_numpy()
    train, ref = (o.day < 180).to_numpy(), o.day.between(180, 209).to_numpy()
    model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
    p = model.predict_proba(X[ref])[:, 1]
    t = min(GRID, key=lambda t: cost(p >= t, y[ref], amount[ref]))
    return o, model, t


def days(o, lo, hi):
    return o.day.between(lo, hi).to_numpy()


def tickets():
    """For each ticket, the orders, scores and days of a normal window and of the window
    the ticket is about, the threshold and the pipeline version of each; the models."""
    o, model, t = deploy()
    v1 = model.predict_proba(pipeline(o))[:, 1]
    oc = inject(o, "cents", 300)  # amounts arrive in cents from day 300
    o3, model3, t3 = deploy({"concept": (240, 0.6)})  # fraud imitates good orders
    v3 = model3.predict_proba(pipeline(o3))[:, 1]
    week = ((293, 299), (300, 306))
    cents = model.predict_proba(pipeline(oc))[:, 1]
    v2 = model.predict_proba(pipeline(o, 2))[:, 1]
    return {1: dict(data=(o, oc), score=(v1, cents), days=week, t=t, code=(1, 1)),
            2: dict(data=(o, o), score=(v1, v2), days=week, t=t, code=(1, 2)),
            3: dict(data=(o3, o3), score=(v3, v3), days=((210, 239), (240, 269)), t=t3,
                    code=(1, 1)),
            4: dict(data=(o, o), score=(v1, v1), days=week, t=t, code=(1, 1)),
            5: dict(data=(o, o), score=(v1, v1), days=((259, 265), (266, 272)), t=t,
                    code=(1, 1)),
            "models": {1: model, 3: model3}}


def latency(stalled, n=20_000, seed=4):
    """Milliseconds per request, in four parts. A stalled store: 3 % of reads wait."""
    rng = np.random.default_rng(seed)
    ms = {"parse": rng.lognormal(np.log(0.3), 0.3, n),
          "read": rng.lognormal(np.log(1.8), 0.4, n),
          "model": rng.lognormal(np.log(1.2), 0.2, n),
          "log": rng.lognormal(np.log(0.2), 0.5, n)}
    if stalled:
        wait = np.where(rng.random(n) < 0.03, rng.uniform(10, 30, n), 0)
        ms["read"] = ms["read"] + wait
    return ms


def symptom(k, T, side):
    """The number ticket k is about, on the normal (0) or the ticket's (1) window."""
    o, s, t = T[k]["data"][side], T[k]["score"][side], T[k]["t"]
    rows = days(o, *T[k]["days"][side])
    if k == 1:
        return (s[rows] >= t).mean()
    if k == 2:
        return s[rows & (o.region == "B").to_numpy()].mean()
    if k == 3:
        known = ((o.chargeback == 1) & (o.label_day < 300)).to_numpy()
        return roc_auc_score(known[rows], s[rows])
    y, amount = o.is_fraud.to_numpy()[rows], o.amount.to_numpy()[rows]
    return ((amount + 15) * ((s[rows] < t) & (y == 1))).sum()


def measure(k, o, s, rows, t):
    """Ticket k's number on the given rows."""
    if k == 1:
        return (s[rows] >= t).mean()
    if k == 2:
        return s[rows & (o.region == "B").to_numpy()].mean()
    if k == 3:
        known = ((o.chargeback == 1) & (o.label_day < 300)).to_numpy()
        return roc_auc_score(known[rows], s[rows])
    y, amount = o.is_fraud.to_numpy()[rows], o.amount.to_numpy()[rows]
    return ((amount + 15) * ((s[rows] < t) & (y == 1))).sum()


def replay(k, T):
    """Old and new code (pipeline version) on old and new data (the two windows):
    the cell where the number moves says what changed."""
    model = T["models"][3 if k == 3 else 1]
    cells = {}
    for code, version in zip(("old", "new"), T[k]["code"], strict=True):
        for data, o, d in zip(("old", "new"), T[k]["data"], T[k]["days"], strict=True):
            s = model.predict_proba(pipeline(o, version))[:, 1]
            cells[code, data] = measure(k, o, s, days(o, *d), T[k]["t"])
    print(f"ticket {k}: {NAME[k]:24s}  old data  new data")
    for code in ("old", "new"):
        print(f"  {code} code {'':22s}" + "".join(
            f"{SHOW[k].format(cells[code, d]):>10s}" for d in ("old", "new")))
    base = cells["old", "old"] - (k == 3)  # for the AUC, compare the errors, 1 - AUC
    moved = [n for n, c in (("code", ("new", "old")), ("data", ("old", "new")))
             if abs((cells[c] - (k == 3)) / base - 1) > 0.1]
    print("  moves with: " + (" and ".join(moved) or "neither"))


T = tickets()
for k in (1, 2, 3, 5):
    replay(k, T)
