"""Exercise 5: which window for 'orders on this card'? Point-in-time windows from 10 minutes to 7 days."""
import lightgbm as lgb
import pandas as pd
from lab.featurestore import FeatureStore, FeatureView
from lab.shopworld import events, features, make_world
from sklearn.metrics import average_precision_score, roc_auc_score

w = make_world(seed=0)
o, y = w.orders, w.orders.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
train, test = (o.day < 240).values, (o.day >= 270).values
fs = FeatureStore(".lab-cache/production-ml/fs02-ex")
windows = {"10min": 600, "1h": 3_600, "6h": 21_600, "24h": 86_400, "7d": 604_800}
for label, s in windows.items():
    fs.register(FeatureView(f"card_orders_{label}", "card_id", s))
fs.ingest(events(w))
for label in windows:
    name = f"card_orders_{label}"
    X = pd.concat([features(o), fs.get_historical(o, [name])], axis=1)
    p = lgb.LGBMClassifier(**params).fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    print(f"{name:16s} AUC {roc_auc_score(y[test], p):.3f}  AP {average_precision_score(y[test], p):.3f}")
