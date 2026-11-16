import hashlib
import time
import urllib.error

import lightgbm as lgb
import numpy as np
from lab.featurestore import FeatureStore, FeatureView
from lab.shopservice import CATEGORICAL, CHECKOUT, Registry, batch_features, post
from lab.shopworld import events, make_world
from sklearn.metrics import roc_auc_score


def acceptance(url, orders, expected, budget_ms=50.0):
    """Every order answered, every score equal to the batch score bit for bit,
    and the 99th percentile of the latency within budget."""
    failures, ms = [], []
    for order, want in zip(orders, expected, strict=True):
        t0 = time.perf_counter()
        try:
            status, body = post(url + "/score", order, timeout=10.0)  # 200x the budget
        except urllib.error.URLError as err:
            raise SystemExit(f"ACCEPTANCE FAILED: no service at {url} "
                             f"({err.reason})") from err
        ms.append(1000 * (time.perf_counter() - t0))
        if status != 200:
            failures.append(f"order {order['order_id']}: "
                            f"status {status}, {body['error']}")
        elif body["score"] != want:
            failures.append(f"order {order['order_id']}: "
                            f"served {body['score']!r}, batch {want!r}")
    if np.percentile(ms, 99) > budget_ms:
        failures.append(f"p99 {np.percentile(ms, 99):.1f} ms "
                        f"over the {budget_ms:g} ms budget")
    return failures


w = make_world(seed=0)
o = w.orders
store = FeatureStore(".lab-cache/production-ml/fs06")  # read offline and online
store.register(FeatureView("card_orders_24h", "card_id", 86_400))
store.register(FeatureView("card_declined_1h", "card_id", 3_600, kind="declined"))
store.ingest(events(w))
VIEWS = ["card_orders_24h", "card_declined_1h"]
history = o[o.day < 210]  # everything the pipeline may learn from on day 270
schema = {c: tuple(float(v) for v in (history[c].min(), history[c].max()))
          for c in CHECKOUT if c not in CATEGORICAL}
schema.update({c: list(values) for c, values in CATEGORICAL.items()})
for c in ("account_age_days", "card_age_days"):  # an age is never negative (ch. 4)
    schema[c] = (0.0, float("inf"))
bad = np.zeros(len(o), bool)
for c, rule in schema.items():
    ok = o[c].between(*rule) if isinstance(rule, tuple) else o[c].isin(rule)
    bad |= ~ok.to_numpy()
X = batch_features(o, store, VIEWS)
y = w.labels_known_at(270).to_numpy()  # chargebacks known on day 270
train = (o.day < 180).to_numpy() & ~bad  # matured: at least 90 days old
val = o.day.between(180, 209).to_numpy()  # at least 60 days old
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
p = model.predict_proba(X[val])[:, 1]
amount = o.amount.to_numpy()[val]
costs = {t: (25 * ((p >= t) & (y[val] == 0)).sum()
             + ((amount + 15) * ((p < t) & (y[val] == 1))).sum()) * 1000 / val.sum()
         for t in np.round(np.arange(0.02, 0.91, 0.02), 2)}
threshold = float(min(costs, key=costs.get))
weights = model.booster_.model_to_string().encode()
manifest = {"weights": hashlib.sha256(weights).hexdigest()[:12],
            "features": {v: store.views[v].version for v in VIEWS},
            "columns": list(X.columns),
            "train_days": [0, 179], "labels_known_at": 270, "threshold": threshold,
            "val_auc": round(roc_auc_score(y[val], p), 3),
            "val_cost": round(costs[threshold])}
reg = Registry(".lab-cache/production-ml/registry06")
version = reg.register("order-risk", model, manifest)
reg.promote("order-risk", version, store, reason="first deployment")
print(f"rows dropped by the schema: {bad[(o.day < 180).to_numpy()].sum()}; "
      f"trained on {train.sum():,}")
print(f"registered v{version}: validation AUC {manifest['val_auc']}, "
      f"${manifest['val_cost']:,} per 1,000, threshold {threshold}")
print("production ->", f"v{reg.resolve('order-risk', 'production')}")
