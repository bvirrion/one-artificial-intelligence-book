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


def show(name, block):
    """One rule's rates by region on days 270-364, and its cost for both regions."""
    print(f"{name}: cost per 1,000 {cost(block, test):.0f}")
    print("  region  block rate     FPR     TPR  precision")
    for r in ("A", "B"):
        v = rates(block, test & (region == r))
        print(f"  {r:6s} {v[0]:10.2%} {v[1]:7.2%} {v[2]:7.1%} {v[3]:10.1%}")


def per_region(thresholds):
    """Block an order when its score reaches its region's threshold."""
    return p >= np.where(region == "A", thresholds["A"], thresholds["B"])


share = block[val].mean()  # demographic parity: each region blocked at this rate
parity = {r: float(np.quantile(p[val & (region == r)], 1 - share)) for r in ("A", "B")}
show(f"one threshold, {t}", block)
show(f"parity, thresholds {parity['A']:.3f} and {parity['B']:.3f}",
     per_region(parity))
