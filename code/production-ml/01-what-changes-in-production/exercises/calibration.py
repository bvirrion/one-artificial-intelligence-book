"""Exercise 4: is the time-split model calibrated on the test months, and what threshold do the costs imply?"""
import lightgbm as lgb
from lab.shopworld import features, make_world

o = make_world(seed=0).orders
X, y = features(o), o.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
train, test = (o.day < 240).values, (o.day >= 270).values
p = lgb.LGBMClassifier(**params).fit(X[train], y[train]).predict_proba(X[test])[:, 1]
yt = y[test]
fraud_cost = (o.amount.values[test][yt == 1] + 15).mean()
print(f"mean cost of a passed fraud ${fraud_cost:.1f}; implied threshold "
      f"{25 / (25 + fraud_cost):.3f}")
edges = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0]
for lo, hi in zip(edges[:-1], edges[1:], strict=True):
    m = (p >= lo) & (p < hi)
    print(f"score {lo:.2f}-{hi:.2f}: {m.sum():6,} orders, mean score {p[m].mean():.3f}, "
          f"fraud rate {yt[m].mean():.3f}")
