"""Exercise 7: train on the values a 10-minute refresh serves, and serve them: does matching the skew help?"""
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
fresh, stale = (FeatureStore(".lab-cache/production-ml/fs02-ex", refresh_s=r) for r in (0, 600))
for fs in (fresh, stale):
    for view in VIEWS:
        fs.register(view)
    fs.ingest(ev)
X = pd.concat([features(o), fresh.get_historical(o, names)], axis=1)
S = features(o)                              # every row as a 10-minute refresh would have served it
for v in VIEWS:
    S[v.name] = [stale.get_online(e, v.name, t) for e, t in zip(o[v.entity], o.ts, strict=True)]
for label, train_on in (("trained on point-in-time values", X), ("trained on served values", S)):
    model = lgb.LGBMClassifier(**params).fit(train_on[train], y[train])
    print(f"{label:32s}: served AUC {roc_auc_score(y[test], model.predict_proba(S[test])[:, 1]):.3f}")
