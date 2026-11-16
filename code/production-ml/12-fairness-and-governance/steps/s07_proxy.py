import lightgbm as lgb
import numpy as np
from lab.shopworld import features, make_world
from sklearn.metrics import roc_auc_score

PARAMS = dict(n_estimators=100, learning_rate=0.1, num_leaves=31, max_bin=63, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
GRID = np.round(np.arange(0.02, 0.91, 0.02), 2)

w = make_world(seed=0, knobs={"drift": 0.0})  # generated: the regions are made up
o = w.orders
y, amount = o.is_fraud.to_numpy() == 1, o.amount.to_numpy()
day, region = o.day.to_numpy(), o.region.to_numpy()
train, val, test = day < 180, (day >= 180) & (day < 270), day >= 270
X = features(o)
model = lgb.LGBMClassifier(**PARAMS).fit(X[train], y[train])
p = model.predict_proba(X)[:, 1]


def cost(block, rows):
    """Chapter 1's cost per 1,000 orders: $25 a good order blocked, amount + $15 a
    fraud passed."""
    lost = 25 * (block & ~y & rows).sum() + ((amount + 15) * (~block & y & rows)).sum()
    return 1000 * lost / rows.sum()


def blocks(X):
    """Train on X, choose the threshold on days 180-269, and block on days 270-364."""
    m = lgb.LGBMClassifier(**PARAMS).fit(X[train], y[train])
    s = m.predict_proba(X)[:, 1]
    g = float(min(GRID, key=lambda g: cost(s >= g, val)))
    return s >= g


prefix = (o.postcode // 10_000).to_numpy()  # the first digit of the delivery postcode
print(f"region from the postcode's first digit: AUC "
      f"{roc_auc_score(region == 'B', prefix):.3f}")
print("inputs                          block rate A  block rate B  cost per 1,000")
for name, Xv in (("with region", X), ("without region", X.drop(columns="region")),
                 ("without region, with prefix",
                  X.drop(columns="region").assign(prefix=prefix))):
    b = blocks(Xv)
    print(f"{name:31s} {b[test & (region == 'A')].mean():12.2%} "
          f"{b[test & (region == 'B')].mean():13.2%} {cost(b, test):15.0f}")
