import os
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.shopworld import FEATURES, OFFSET_HOURS, features, make_world

CHECKOUT = [c for c in FEATURES if c != "hour_local"]  # columns the request carries
COLS = CHECKOUT + ["hour_local", "hours_since_card_prev"]
os.environ["TZ"] = "UTC"  # the production containers run on UTC
time.tzset()


def batch_features(orders: pd.DataFrame) -> pd.DataFrame:
    """The training pipeline: one vectorised pass over a table of orders."""
    X = features(orders, CHECKOUT)
    X["hour_local"] = (orders.ts // 3600 + OFFSET_HOURS) % 24  # the shop's clock
    gap = orders.groupby("card_id").ts.diff() / 3600  # since the card's previous order
    X["hours_since_card_prev"] = gap  # NaN for a card's first order
    return X[COLS]


def online_features(order: dict, last_seen: dict) -> dict:
    """The checkout service: one order at a time, written by another team."""
    x = {c: order[c] for c in CHECKOUT}
    x["hour_local"] = datetime.fromtimestamp(order["ts"]).hour  # the server's clock
    prev = last_seen.get(order["card_id"])
    x["hours_since_card_prev"] = (order["ts"] - prev) / 3600 if prev else 0.0
    return x


def serve(orders: pd.DataFrame) -> pd.DataFrame:
    """Replay orders through the service; it remembers each card's last order."""
    last_seen, rows = {}, []
    for order in orders.to_dict("records"):
        rows.append(online_features(order, last_seen))
        last_seen[order["card_id"]] = order["ts"]
    return features(pd.DataFrame(rows, index=orders.index), COLS)


o = make_world(seed=0).orders
X = batch_features(o)
S = serve(o)
y, amount = o.is_fraud.values, o.amount.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
train, val = (o.day < 240).values, o.day.between(240, 269).values
test = (o.day >= 270).values


def cost(block, m):  # per 1,000 orders, chapter 1's costs
    return 1000 * (25 * (block & (y[m] == 0)).sum()
                   + (amount[m] + 15)[~block & (y[m] == 1)].sum()) / m.sum()


model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
pv = model.predict_proba(X[val])[:, 1]
grid = np.round(np.arange(0.02, 0.91, 0.02), 2)
t = grid[int(np.argmin([cost(pv >= g, val) for g in grid]))]
LOG = Path(".lab-cache/production-ml/serve_log.jsonl")  # what the service writes
LOG.parent.mkdir(parents=True, exist_ok=True)
scores = model.predict_proba(S[test])[:, 1]  # the service scores and logs each request
log = S[test].astype({c: str for c in ("device", "category", "region")})
log.insert(0, "order_id", o.order_id[test])
log = log.assign(model="risk-v1", score=scores.round(6), blocked=scores >= t)
log.to_json(LOG, orient="records", lines=True)


def mismatch(a: pd.Series, b: pd.Series) -> float:
    """Share of rows where two copies of a feature differ; NaN only matches NaN."""
    if a.dtype.kind in "fi" and b.dtype.kind in "fi":
        same = np.isclose(a, b, rtol=1e-9, atol=1e-6) | (a.isna() & b.isna())
    else:
        same = a.astype(str) == b.astype(str)
    return float(1 - same.mean())


served = pd.read_json(LOG, lines=True).set_index("order_id")  # the log, read back
again = batch_features(o).set_index(o.order_id).loc[served.index]  # the pipeline, rerun
logged = features(served, COLS)  # the served vectors, typed as in training
base = model.predict_proba(again[COLS])[:, 1]
rows = []
for c in COLS:  # swap one feature for its served copy: how many decisions change?
    p = model.predict_proba(again[COLS].assign(**{c: logged[c]}))[:, 1]
    rows.append(dict(feature=c, mismatch=mismatch(again[c], served[c]),
                     decisions_changed=int(((p >= t) != (base >= t)).sum()),
                     mean_abs_change=float(np.abs(p - base).mean())))
report = pd.DataFrame(rows).sort_values("decisions_changed", ascending=False)
fmt = {"mismatch": "{:.2%}".format, "mean_abs_change": "{:.4f}".format}
print(report.head(4).to_string(index=False, formatters=fmt))
