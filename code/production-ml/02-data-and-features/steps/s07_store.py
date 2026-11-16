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
VIEWS = [FeatureView("card_orders_24h", "card_id", 86_400),
         FeatureView("device_orders_24h", "device_id", 86_400),
         FeatureView("card_declined_1h", "card_id", 3_600, kind="declined"),
         FeatureView("user_logins_1h", "user_id", 3_600, kind="login")]
fs = FeatureStore(".lab-cache/production-ml/fs02")
for view in VIEWS:
    fs.register(view)
fs.ingest(events(w))
names = [v.name for v in VIEWS]
X = pd.concat([features(o), fs.get_historical(o, names)], axis=1)  # point in time
for cols in (names[:1], names):
    Xc = X[list(features(o).columns) + cols]
    model = lgb.LGBMClassifier(**params).fit(Xc[train], y[train])
    p = model.predict_proba(Xc[test])[:, 1]
    print(f"+ {len(cols)} view(s): AUC {roc_auc_score(y[test], p):.3f}, "
          f"AP {average_precision_score(y[test], p):.3f}")
