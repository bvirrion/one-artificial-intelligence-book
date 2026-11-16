"""The chapter's world, model, cost and per-region rates, shared by the exercises."""
import lightgbm as lgb
import numpy as np
from lab.shopworld import features, make_world

PARAMS = dict(n_estimators=100, learning_rate=0.1, num_leaves=31, max_bin=63, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
GRID = np.round(np.arange(0.02, 0.91, 0.02), 2)
FINE = np.round(np.arange(0.005, 0.951, 0.005), 3)

w = make_world(seed=0, knobs={"drift": 0.0})
o = w.orders
y, amount = o.is_fraud.to_numpy() == 1, o.amount.to_numpy()
day, region = o.day.to_numpy(), o.region.to_numpy()
train, val, test = day < 180, (day >= 180) & (day < 270), day >= 270
X = features(o)


def fit(Xv=X, rows=train):
    """Scores of every order from a model trained on `rows`."""
    return lgb.LGBMClassifier(**PARAMS).fit(Xv[rows], y[rows]).predict_proba(Xv)[:, 1]


def cost(block, rows):
    """Cost per 1,000 orders: $25 a good order blocked, amount + $15 a fraud passed."""
    lost = 25 * (block & ~y & rows).sum() + ((amount + 15) * (~block & y & rows)).sum()
    return 1000 * lost / rows.sum()


def best(p, rows=val, grid=GRID):
    """The threshold of lowest cost on `rows`."""
    return float(min(grid, key=lambda g: cost(p >= g, rows)))


def rates(block, rows):
    """Block rate, FPR, TPR and precision of one group."""
    b, f = block[rows], y[rows]
    return np.array([b.mean(), b[~f].mean(), b[f].mean(), f[b].mean() if b.any() else 0])


def per_region(p, thresholds):
    """Block each region's orders above its own threshold."""
    out = np.zeros(len(p), bool)
    for r, g in thresholds.items():
        out |= (region == r) & (p >= g)
    return out


def table(name, block):
    """One line per region on the test days."""
    print(f"{name}: cost per 1,000 {cost(block, test):.0f}")
    for r in ("A", "B"):
        b, fpr, tpr, ppv = rates(block, test & (region == r))
        print(f"  {r}  block {b:6.2%}  FPR {fpr:6.2%}  TPR {tpr:6.1%}  precision {ppv:6.1%}")
