"""Write the chart data of ch. 2: offline and served AUC for each way of joining one card-count feature
(auc_variants.csv), and the served AUC of the four-view model against the online store's refresh interval
(refresh.csv)."""
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from lab.featurestore import FeatureStore, FeatureView
from lab.shopworld import events, features, make_world
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figdata/production-ml/02-data-and-features"
OUT.mkdir(parents=True, exist_ok=True)
w = make_world(seed=0)
o, y = w.orders, w.orders.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
train, test = (o.day < 240).values, (o.day >= 270).values
ev = events(w)
VIEWS = [FeatureView("card_orders_24h", "card_id", 86_400),
         FeatureView("device_orders_24h", "device_id", 86_400),
         FeatureView("card_declined_1h", "card_id", 3_600, kind="declined"),
         FeatureView("user_logins_1h", "user_id", 3_600, kind="login")]
names = [v.name for v in VIEWS]

# 1. One feature, four joins: the value training sees and the value checkout reads.
fs = FeatureStore(".lab-cache/production-ml/fs02-fig")
fs.register(VIEWS[0])
fs.ingest(ev)
honest = fs.get_historical(o, ["card_orders_24h"]).card_orders_24h.to_numpy()
inclusive = fs.get_historical(o, ["card_orders_24h"], include_current=True).card_orders_24h.to_numpy()
daily = o.groupby(["card_id", "day"]).size().rename("n").reset_index()
same_day = o[["card_id", "day"]].merge(daily, on=["card_id", "day"], how="left").n.to_numpy()
yesterday = o[["card_id", "day"]].merge(daily.assign(day=daily.day + 1), on=["card_id", "day"],
                                        how="left").n.fillna(0).to_numpy()
lines = ["x,variant,offline,served"]
for x, (name, off, srv) in enumerate([("none", None, None), ("same-day table", same_day, yesterday),
                                      ("inclusive window", inclusive, inclusive - 1),
                                      ("point in time", honest, honest)]):
    Xo, Xs = features(o), features(o)
    if off is not None:
        Xo["card_orders"], Xs["card_orders"] = off, srv
    m = lgb.LGBMClassifier(**params).fit(Xo[train], y[train])
    a = [roc_auc_score(y[test], m.predict_proba(X[test])[:, 1]) for X in (Xo, Xs)]
    lines.append(f"{x},{name},{a[0]:.4f},{a[1]:.4f}")
(OUT / "auc_variants.csv").write_text("\n".join(lines) + "\n")

# 2. Four views, served from an online store refreshed every `refresh` seconds.
lines, model = ["refresh_min,served"], None
for refresh in (0, 60, 300, 600, 1_800, 3_600):
    fs = FeatureStore(".lab-cache/production-ml/fs02-fig", refresh_s=refresh)
    for view in VIEWS:
        fs.register(view)
    fs.ingest(ev)
    if model is None:
        X = pd.concat([features(o), fs.get_historical(o, names)], axis=1)
        model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
    Xs = X[test].copy()
    for v in VIEWS:
        Xs[v.name] = [fs.get_online(e, v.name, t) for e, t in zip(o[test][v.entity], o[test].ts, strict=True)]
    lines.append(f"{refresh / 60:g},{roc_auc_score(y[test], model.predict_proba(Xs)[:, 1]):.4f}")
(OUT / "refresh.csv").write_text("\n".join(lines) + "\n")
