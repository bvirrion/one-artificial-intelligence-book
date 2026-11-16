import lightgbm as lgb
import numpy as np
from lab.shopworld import features, make_world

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


t = float(min(GRID, key=lambda g: cost(p >= g, val)))
block = p >= t
print(f"threshold {t}, chosen on days 180-269; days 270-364 below")
print("region   orders  fraud rate  mean score  block rate  cost per 1,000")
for r in ("A", "B"):
    rows = test & (region == r)
    print(f"{r:6s} {rows.sum():8,d} {y[rows].mean():10.2%} {p[rows].mean():11.4f} "
          f"{block[rows].mean():11.2%} {cost(block, rows):15.0f}")
