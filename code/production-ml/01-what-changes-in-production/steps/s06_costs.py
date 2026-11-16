import lightgbm as lgb
import numpy as np
from lab.shopworld import features, make_world

o = make_world(seed=0).orders
X, y = features(o), o.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
BLOCK_GOOD = 25.0  # assumed: lost margin and an annoyed customer
FEE = 15.0         # assumed: a passed fraud costs its amount plus a chargeback fee


def cost(block, y, amount):  # per 1,000 orders
    return 1000 * (BLOCK_GOOD * (block & (y == 0)).sum()
                   + (amount + FEE)[~block & (y == 1)].sum()) / len(y)


train, test = (o.day < 240).values, (o.day >= 270).values
val = o.day.between(240, 269).values
model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
pv, pt = (model.predict_proba(X[m])[:, 1] for m in (val, test))
rng = np.random.default_rng(0)
fraud, good = np.flatnonzero(train & (y == 1)), np.flatnonzero(train & (y == 0))
keep = np.concatenate([fraud, rng.choice(good, len(fraud), replace=False)])
balanced = lgb.LGBMClassifier(**params).fit(X.iloc[keep], y[keep])  # s05's model
pbal = balanced.predict_proba(X[test])[:, 1]
grid = np.round(np.arange(0.01, 0.51, 0.01), 2)
cv = [cost(pv >= t, y[val], o.amount.values[val]) for t in grid]
best = grid[int(np.argmin(cv))]  # chosen on the validation month
yt, at = y[test], o.amount.values[test]
rule = ((o.ship_bill_mismatch == 1) & (o.new_device == 1)
        | (o.card_age_days < 1) & (o.amount > 150)).values[test]
for name, block in [("block nothing", np.zeros(len(yt), bool)), ("old rule", rule),
                    ("balanced 0.5", pbal >= 0.5), ("model at 0.5", pt >= 0.5),
                    (f"model at {best}", pt >= best)]:
    print(f"{name:15s} blocks {block.mean():6.2%}  "
          f"recall {block[yt == 1].mean():6.1%}  "
          f"cost per 1,000 orders ${cost(block, yt, at):8,.0f}")
