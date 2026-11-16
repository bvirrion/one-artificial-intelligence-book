import lightgbm as lgb
import numpy as np
from lab.shopworld import features, make_world

o = make_world(seed=0).orders
X, y = features(o), o.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
rng = np.random.default_rng(0)
early = (o.day < 240).values
good = np.flatnonzero(early & (y == 0))
fraud = np.flatnonzero(early & (y == 1))
keep = np.concatenate([fraud, rng.choice(good, len(fraud), replace=False)])
model = lgb.LGBMClassifier(**params).fit(X.iloc[keep], y[keep])  # a balanced sample

val = np.flatnonzero((o.day >= 240).values & (o.day < 270).values)
vb = np.concatenate([val[y[val] == 1],
                     rng.choice(val[y[val] == 0], y[val].sum(), replace=False)])
pb = model.predict_proba(X.iloc[vb])[:, 1]
print(f"balanced validation: at 0.5, recall {np.mean(pb[y[vb] == 1] >= 0.5):.1%}, "
      f"precision {np.mean(y[vb][pb >= 0.5]):.1%}")

test = (o.day >= 270).values
p = model.predict_proba(X[test])[:, 1]
block, yt = p >= 0.5, y[test]
print(f"real test ({yt.mean():.2%} fraud): block {block.mean():.1%} of orders, recall "
      f"{block[yt == 1].mean():.1%}, precision {yt[block].mean():.1%}")
print(f"good orders blocked {(block & (yt == 0)).sum():,}, "
      f"frauds caught {(block & (yt == 1)).sum():,}")
