import lightgbm as lgb
import numpy as np
from lab.driftdetect import bbse, confusion
from lab.shopworld import features, make_world

params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
SCENARIOS = {"none": {}, "covariate": {"covariate": (240, 1.0)},
             "label": {"label": (240, 3.0)}, "concept": {"concept": (240, 1.0)}}
base = make_world(seed=0, knobs={"drift": 0})  # one shift at a time: no slow drift
o = base.orders
X, y, amount = features(o), o.is_fraud.to_numpy(), o.amount.to_numpy()
train, ref = (o.day < 150).to_numpy(), o.day.between(150, 209).to_numpy()
model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
p_ref = model.predict_proba(X[ref])[:, 1]
GRID = np.round(np.arange(0.02, 0.91, 0.02), 2)


def cost(block, labels, amounts):
    """Chapter 1's cost per 1,000 orders: $25 a good order blocked, amount + $15."""
    return (25 * (block & (labels == 0)).sum()
            + ((amounts + 15) * (~block & (labels == 1))).sum()) * 1000 / len(labels)


threshold = min(GRID, key=lambda t: cost(p_ref >= t, y[ref], amount[ref]))


def after(knobs, first=240, last=299):
    """Days first to last of the shop, knobs on from day 240: X, labels, amounts."""
    w = make_world(seed=0, knobs={"drift": 0, **knobs}).orders
    now = w.day.between(first, last).to_numpy()
    return features(w)[now], w.is_fraud.to_numpy()[now], w.amount.to_numpy()[now]


C = confusion(p_ref >= threshold, y[ref])
rng = np.random.default_rng(0)
print("wave  true rate  estimated  error   bootstrap 90% interval")
for k in (1.0, 1.5, 2.0, 3.0, 4.0):
    Xs, ys, _ = after({"label": (240, k)})
    pred = model.predict_proba(Xs)[:, 1] >= threshold
    est = bbse(C, pred)["prior_cur"][1]
    boot = []
    for _ in range(200):  # resample the reference days and the current days
        i = rng.integers(0, ref.sum(), ref.sum())
        j = rng.integers(0, len(pred), len(pred))
        Cb = confusion((p_ref >= threshold)[i], y[ref][i])
        boot.append(bbse(Cb, pred[j])["prior_cur"][1])
    lo, hi = np.percentile(boot, [5, 95])
    print(f"x{k:<4g} {ys.mean():9.4f}  {est:9.4f}  {est / ys.mean() - 1:+6.1%}   "
          f"[{lo:.4f}, {hi:.4f}]")
