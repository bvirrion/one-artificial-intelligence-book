import hashlib

import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.featurestore import FeatureStore, FeatureView
from lab.shopworld import events, features, make_world
from sklearn.metrics import roc_auc_score

w = make_world(seed=0)
o, y = w.orders, w.orders.is_fraud.to_numpy()
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
train, val = (o.day < 240).to_numpy(), o.day.between(240, 269).to_numpy()
fs = FeatureStore(".lab-cache/production-ml/fs05")
for view in (FeatureView("card_orders_24h", "card_id", 86_400),
             FeatureView("device_orders_24h", "device_id", 86_400),
             FeatureView("card_declined_1h", "card_id", 3_600, kind="declined"),
             FeatureView("user_logins_1h", "user_id", 3_600, kind="login")):
    fs.register(view)
ev = events(w)  # the event log: logins, declines, orders
fs.ingest(ev)
GRID = np.round(np.arange(0.02, 0.91, 0.02), 2)


def matrix(rows, views, store=fs):
    """The checkout columns and the views' point-in-time values for each order."""
    return pd.concat([features(rows), store.get_historical(rows, views)], axis=1)


def cost(p, rows, t):
    """Per 1,000 orders: $25 per good order blocked, amount + $15 per fraud passed."""
    block, fraud, amount = p[rows] >= t, y[rows] == 1, o.amount.to_numpy()[rows]
    lost = 25 * (block & ~fraud).sum() + ((amount + 15) * (~block & fraud)).sum()
    return 1000 * lost / rows.sum()


def train_version(views):
    """Train on days 0-239, choose the threshold on 240-269, and describe the result."""
    X = matrix(o, views)
    model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
    p = model.predict_proba(X)[:, 1]
    t = float(min(GRID, key=lambda g: cost(p, val, g)))
    weights = hashlib.sha256(model.booster_.model_to_string().encode()).hexdigest()[:12]
    manifest = {"weights": weights, "features": {v: fs.views[v].version for v in views},
                "columns": list(X.columns), "train_days": [0, 239], "threshold": t,
                "val_auc": round(roc_auc_score(y[val], p[val]), 3),
                "val_cost": round(cost(p, val, t))}
    return model, manifest


model, manifest = train_version(["card_orders_24h"])
for key, value in manifest.items():
    print(f"{key:9s}", f"{len(value)} names" if key == "columns" else value)
