"""Weekend problem: what a leaky feature promises and what it delivers, in dollars per 1,000 test orders.

Each variant adds one card-count feature to the checkout columns. The threshold is chosen on the validation month
(days 240-269) with the values the training pipeline computes; the cost is then measured on the test months twice:
with those values (the promise) and with the values checkout can read (the delivery). Costs as in chapter 1."""
import lightgbm as lgb
import numpy as np
from lab.featurestore import FeatureStore, FeatureView
from lab.shopworld import events, features, make_world
from sklearn.metrics import roc_auc_score

BLOCK_GOOD, FEE = 25.0, 15.0
w = make_world(seed=0)
o, y = w.orders, w.orders.is_fraud.values
amount = o.amount.to_numpy()
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
train, val, test = (o.day < 240).values, o.day.between(240, 269).values, (o.day >= 270).values


def cost(block, m):
    return 1000 * (BLOCK_GOOD * (block & (y[m] == 0)).sum() + (amount[m] + FEE)[~block & (y[m] == 1)].sum()) / m.sum()


fs = FeatureStore(".lab-cache/production-ml/fs02-ex")
fs.register(FeatureView("card_orders_24h", "card_id", 86_400))
fs.ingest(events(w))
honest = fs.get_historical(o, ["card_orders_24h"]).card_orders_24h.to_numpy()
inclusive = fs.get_historical(o, ["card_orders_24h"], include_current=True).card_orders_24h.to_numpy()
daily = o.groupby(["card_id", "day"]).size().rename("n").reset_index()
same_day = o[["card_id", "day"]].merge(daily, on=["card_id", "day"], how="left").n.to_numpy()
yesterday = o[["card_id", "day"]].merge(daily.assign(day=daily.day + 1), on=["card_id", "day"],
                                        how="left").n.fillna(0).to_numpy()
variants = {"none": (None, None), "point in time": (honest, honest),
            "inclusive window": (inclusive, inclusive - 1), "same-day table": (same_day, yesterday)}
grid = np.round(np.arange(0.02, 0.91, 0.02), 2)
print(f"block nothing: ${cost(np.zeros(test.sum(), bool), test):,.0f} per 1,000 test orders")
for name, (offline, served) in variants.items():
    Xo, Xs = features(o), features(o)
    if offline is not None:
        Xo["card_orders"], Xs["card_orders"] = offline, served
    model = lgb.LGBMClassifier(**params).fit(Xo[train], y[train])
    pv = model.predict_proba(Xo[val])[:, 1]
    t = grid[int(np.argmin([cost(pv >= g, val) for g in grid]))]
    po, ps = (model.predict_proba(X[test])[:, 1] for X in (Xo, Xs))
    print(f"{name:16s} t {t:.2f}  AUC offline {roc_auc_score(y[test], po):.3f} served "
          f"{roc_auc_score(y[test], ps):.3f}  promised ${cost(po >= t, test):,.0f}  "
          f"delivered ${cost(ps >= t, test):,.0f}  blocks {np.mean(po >= t):.2%} offline, "
          f"{np.mean(ps >= t):.2%} served, recall {np.mean(po[y[test] == 1] >= t):.1%} offline, "
          f"{np.mean(ps[y[test] == 1] >= t):.1%} served")
