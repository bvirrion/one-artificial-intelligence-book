"""Exercise 7: split by account instead of by card, and score on the late orders as s04 does."""
import lightgbm as lgb
import numpy as np
from lab.shopworld import features, make_world
from sklearn.metrics import roc_auc_score

o = make_world(seed=0).orders
X, y = features(o), o.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
late = (o.day >= 270).values
users = o.user_id.unique()
held = users[np.random.default_rng(0).random(len(users)) < 0.2]
test = o.user_id.isin(held).values
model = lgb.LGBMClassifier(**params).fit(X[~test], y[~test])
s = test & late
print(f"random accounts  AUC {roc_auc_score(y[s], model.predict_proba(X[s])[:, 1]):.3f} "
      f"on {s.sum():,} late orders ({y[s].sum()} frauds)")
