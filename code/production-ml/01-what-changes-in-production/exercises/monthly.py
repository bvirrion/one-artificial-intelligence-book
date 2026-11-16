"""Exercise 8: retrain at the start of each test month on everything known 30 days earlier."""
import lightgbm as lgb
from lab.shopworld import features, make_world
from sklearn.metrics import roc_auc_score

o = make_world(seed=0).orders
X, y = features(o), o.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
month = o.day * 12 // 365 + 1
fixed = lgb.LGBMClassifier(**params).fit(X[o.day < 240], y[o.day < 240])
for m in (10, 11, 12):
    start = o.day[month == m].min()
    fresh = lgb.LGBMClassifier(**params).fit(X[o.day < start - 30], y[o.day < start - 30])
    s = month == m
    print(f"month {m}: fixed model {roc_auc_score(y[s], fixed.predict_proba(X[s])[:, 1]):.3f}, "
          f"retrained {roc_auc_score(y[s], fresh.predict_proba(X[s])[:, 1]):.3f}")
