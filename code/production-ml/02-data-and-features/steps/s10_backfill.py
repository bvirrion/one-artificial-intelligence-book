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
fs = FeatureStore(".lab-cache/production-ml/fs02")
fs.register(FeatureView("card_declined_30d", "card_id", 30 * 86_400, kind="declined"))
fs.ingest(events(w))
name = "card_declined_30d"
event_time = fs.get_historical(o, [name])  # each row as of its own order
today = o.assign(ts=o.ts.max() + 1)  # the job's run time stamped on every row
processing_time = fs.get_historical(today, [name])
served = event_time[test]  # checkout always reads the value as of the request
for label, back in (("event time", event_time), ("processing time", processing_time)):
    X = pd.concat([features(o), back], axis=1)
    model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
    offline = roc_auc_score(y[test], model.predict_proba(X[test])[:, 1])
    Xs = pd.concat([features(o)[test], served], axis=1)
    online = roc_auc_score(y[test], model.predict_proba(Xs)[:, 1])
    nonzero = (back[name][train] > 0).mean()
    print(f"{label:15s}: nonzero on {nonzero:.2%} of training rows, "
          f"offline AUC {offline:.3f}, served {online:.3f}")
