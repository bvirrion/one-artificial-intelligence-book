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


def rates(block, rows):
    """What the decisions do to one group: block rate, false-positive rate (good
    orders blocked), true-positive rate (frauds blocked), precision, and the mean
    score minus the fraud rate (calibration in the large)."""
    b, f, s = block[rows], y[rows], p[rows]
    return np.array([b.mean(), b[~f].mean(), b[f].mean(), f[b].mean() if b.any() else 0,
                     s.mean() - f.mean()])


def interval(block, rows, n=200, seed=0):
    """Each rate with a 95 % bootstrap interval over the group's orders."""
    idx, rng = np.flatnonzero(rows), np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        pick = np.zeros(len(rows), int)
        np.add.at(pick, rng.choice(idx, len(idx)), 1)
        b, f, s = np.repeat(block, pick), np.repeat(y, pick), np.repeat(p, pick)
        draws.append([b.mean(), b[~f].mean(), b[f].mean(), f[b].mean(),
                      s.mean() - f.mean()])
    return rates(block, rows), np.percentile(draws, [2.5, 97.5], axis=0)


NAMES = ["block rate", "FPR", "TPR", "precision", "score - rate"]
post = o.postcode.to_numpy()
groups = {"region B": test & (region == "B"),
          "district C": test & (region == "B") & (post >= 50_000) & (post < 52_000)}
for name, rows in groups.items():
    point, (lo, hi) = interval(block, rows)
    print(f"{name}: {rows.sum():,} orders, {(y & rows).sum()} frauds")
    for k in (1, 2):
        print(f"  {NAMES[k]:4s} {point[k]:7.2%}  [{lo[k]:.2%}, {hi[k]:.2%}]")
tpr, rate = interval(block, groups["region B"])[0][2], y[groups["region B"]].mean()
for half in (0.10, 0.05, 0.02):
    frauds = 1.96 ** 2 * tpr * (1 - tpr) / half ** 2
    print(f"TPR within +-{half:.0%}: {frauds:,.0f} frauds, {frauds / rate:,.0f} orders")
