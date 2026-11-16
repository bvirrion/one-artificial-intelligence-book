import lightgbm as lgb
import pandas as pd
from lab.featurestore import FeatureStore, FeatureView
from lab.shopworld import events, features, make_world
from sklearn.metrics import roc_auc_score

w = make_world(seed=0)
o, y = w.orders, w.orders.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
train, test = (o.day < 240).values, (o.day >= 270).values
VIEWS = [FeatureView("card_orders_24h", "card_id", 86_400),
         FeatureView("device_orders_24h", "device_id", 86_400),
         FeatureView("card_declined_1h", "card_id", 3_600, kind="declined"),
         FeatureView("user_logins_1h", "user_id", 3_600, kind="login")]
ev, names = events(w), [v.name for v in VIEWS]
for refresh in (0, 600, 3_600):
    fs = FeatureStore(".lab-cache/production-ml/fs02", refresh_s=refresh)
    for view in VIEWS:
        fs.register(view)
    fs.ingest(ev)
    if refresh == 0:
        X = pd.concat([features(o), fs.get_historical(o, names)], axis=1)
        model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
    Xs = X[test].copy()
    for v in VIEWS:  # what checkout reads: only what the last refresh made visible
        Xs[v.name] = [fs.get_online(e, v.name, t)
                      for e, t in zip(o[test][v.entity], o[test].ts, strict=True)]
    had = X[test].card_declined_1h > 0  # orders with a decline in the hour before them
    seen = (Xs.card_declined_1h[had] > 0).mean()
    auc = roc_auc_score(y[test], model.predict_proba(Xs)[:, 1])
    print(f"refresh every {refresh:4d} s: served AUC {auc:.3f}, "
          f"a recent decline visible on {seen:.0%}")
