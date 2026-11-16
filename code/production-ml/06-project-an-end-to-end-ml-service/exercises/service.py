"""Shared pieces of chapter 6's exercises and benches: the pipeline of s02-s03, one registered model, one day."""
import hashlib
import time
import urllib.error

import lightgbm as lgb
import numpy as np
from lab.featurestore import FeatureStore, FeatureView
from lab.shopservice import CATEGORICAL, CHECKOUT, Registry, batch_features, payload, post
from lab.shopworld import events, make_world

w = make_world(seed=0)
o = w.orders
store = FeatureStore(".lab-cache/production-ml/fs06-ex")
store.register(FeatureView("card_orders_24h", "card_id", 86_400))
store.register(FeatureView("card_declined_1h", "card_id", 3_600, kind="declined"))
store.ingest(events(w))
VIEWS = ["card_orders_24h", "card_declined_1h"]
history = o[o.day < 210]
schema = {c: tuple(float(v) for v in (history[c].min(), history[c].max()))
          for c in CHECKOUT if c not in CATEGORICAL}
schema.update({c: list(values) for c, values in CATEGORICAL.items()})
for c in ("account_age_days", "card_age_days"):
    schema[c] = (0.0, float("inf"))
bad = np.zeros(len(o), bool)
for c, rule in schema.items():
    ok = o[c].between(*rule) if isinstance(rule, tuple) else o[c].isin(rule)
    bad |= ~ok.to_numpy()
X = batch_features(o, store, VIEWS)
y = w.labels_known_at(270).to_numpy()
train = (o.day < 180).to_numpy() & ~bad
val = o.day.between(180, 209).to_numpy()
PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
GRID = np.round(np.arange(0.02, 0.91, 0.02), 2)


def cost_per_1000(p, labels, amount, t):
    return (25 * ((p >= t) & (labels == 0)).sum()
            + ((amount + 15) * ((p < t) & (labels == 1))).sum()) * 1000 / len(p)


def fit(params=PARAMS):
    """Train on the matured days, choose the threshold on validation, return (model, manifest)."""
    model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
    p = model.predict_proba(X[val])[:, 1]
    amount = o.amount.to_numpy()[val]
    costs = {t: cost_per_1000(p, y[val], amount, t) for t in GRID}
    threshold = float(min(costs, key=costs.get))
    weights = hashlib.sha256(model.booster_.model_to_string().encode()).hexdigest()[:12]
    manifest = {"weights": weights, "features": {v: store.views[v].version for v in VIEWS},
                "columns": list(X.columns), "threshold": threshold}
    return model, manifest


def registry():
    """The registry with v1 of s03 under production."""
    reg = Registry(".lab-cache/production-ml/registry06-ex")
    model, manifest = fit()
    version = reg.register("order-risk", model, manifest)
    reg.promote("order-risk", version, store, reason="first deployment")
    return reg


DAY = o[o.day == 270]
ORDERS = [payload(row) for _, row in DAY.iterrows()]


def expected(reg):
    booster, m = reg.load("order-risk", reg.resolve("order-risk", "production"))
    return booster.predict(batch_features(DAY, store, VIEWS)[m["columns"]]).tolist()


def acceptance(url, orders, want, budget_ms=50.0, tol=0.0):
    """As in the steps, with an optional tolerance on the score (exercise 5)."""
    failures, ms = [], []
    for order, target in zip(orders, want, strict=True):
        t0 = time.perf_counter()
        try:
            status, body = post(url + "/score", order, timeout=10.0)  # 200x the budget
        except urllib.error.URLError as err:
            raise SystemExit(f"no service at {url} ({err.reason})") from err
        ms.append(1000 * (time.perf_counter() - t0))
        if status != 200:
            failures.append(f"order {order['order_id']}: status {status}")
        elif abs(body["score"] - target) > tol:
            failures.append(f"order {order['order_id']}: served {body['score']!r}, batch {target!r}")
    if np.percentile(ms, 99) > budget_ms:
        failures.append(f"p99 {np.percentile(ms, 99):.1f} ms over the {budget_ms:g} ms budget")
    return failures
