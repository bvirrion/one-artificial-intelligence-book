import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.featurestore import FeatureStore, FeatureView
from lab.shopworld import events, features, make_world
from sklearn.metrics import roc_auc_score

w = make_world(seed=0)
o, y = w.orders, w.orders.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
train, late = (o.day < 240).values, (o.day >= 300).values
VIEWS = [FeatureView("card_orders_24h", "card_id", 86_400),
         FeatureView("device_orders_24h", "device_id", 86_400),
         FeatureView("card_declined_1h", "card_id", 3_600, kind="declined"),
         FeatureView("user_logins_1h", "user_id", 3_600, kind="login")]
ev, names = events(w), [v.name for v in VIEWS]
stall = o.ts[o.day >= 300].min()  # the ingestion job dies on the morning of day 300
cut = ev[ev.ts < stall]
for label, log, ttl in (("healthy", ev, None), ("stalled, no TTL", cut, None),
                        ("stalled, TTL 2 h", cut, 7_200)):
    fs = FeatureStore(".lab-cache/production-ml/fs02", ttl_s=ttl)
    for view in VIEWS:
        fs.register(view)
    fs.ingest(log)
    if label == "healthy":
        X = pd.concat([features(o), fs.get_historical(o, names)], axis=1)
        model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
        # the fallback: the model without the store's features
        base = lgb.LGBMClassifier(**params).fit(features(o)[train], y[train])
    Xs = X[late].copy()
    for v in VIEWS:
        Xs[v.name] = [fs.get_online(e, v.name, t)
                      for e, t in zip(o[late][v.entity], o[late].ts, strict=True)]
    missing = Xs.isna().any(axis=1).to_numpy()  # the service sees it; the model cannot
    p = np.where(missing, base.predict_proba(features(o)[late])[:, 1],
                 model.predict_proba(Xs)[:, 1])
    zero = (Xs.card_orders_24h.fillna(0) == 0).mean()
    print(f"{label:16s}: served AUC {roc_auc_score(y[late], p):.3f}, "
          f"missing on {missing.mean():.2%}, card_orders_24h is 0 on {zero:.2%}")
