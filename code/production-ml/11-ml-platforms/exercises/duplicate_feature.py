"""Exercise 5: the promotion team's orders_per_card_day (earlier orders of the card on
the same calendar day) and the risk team's card_orders_24h (orders of the card in the 24
hours before). A model trained on one and served the other, against a model trained
and served on the same, on days 270-364."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.featurestore import FeatureStore, FeatureView
from lab.shopworld import events, features, make_world

PARAMS = dict(n_estimators=100, learning_rate=0.1, num_leaves=31, max_bin=63, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
GRID = np.round(np.arange(0.02, 0.91, 0.02), 2)

w = make_world(seed=0)
o = w.orders
store = FeatureStore(".lab-cache/production-ml/fs11-duplicate")
store.register(FeatureView("card_orders_24h", "card_id", 86_400))
store.ingest(events(w))
versions = {
    "rolling 24 h": store.get_historical(o, ["card_orders_24h"])["card_orders_24h"],
    "calendar day": pd.Series(o.sort_values("ts").groupby(["card_id", "day"]).cumcount()
                              .sort_index().to_numpy(), index=o.index, dtype=float)}
y, amount, day = o.is_fraud.to_numpy() == 1, o.amount.to_numpy(), o.day.to_numpy()
train, val, test = day < 240, (day >= 240) & (day < 270), day >= 270


def cost(p, rows, t):
    block = p[rows] >= t
    lost = 25 * (block & ~y[rows]).sum() + ((amount[rows] + 15) * (~block & y[rows])).sum()
    return 1000 * lost / rows.sum()


def matrix(name):
    return features(o).assign(card_orders=versions[name].to_numpy())


print("trained on       served on        threshold  block rate  cost per 1,000")
for trained in versions:
    model = lgb.LGBMClassifier(**PARAMS).fit(matrix(trained)[train], y[train])
    p_val = model.predict_proba(matrix(trained))[:, 1]
    t = float(min(GRID, key=lambda g: cost(p_val, val, g)))
    for served in versions:
        p = model.predict_proba(matrix(served))[:, 1]
        print(f"{trained:16s} {served:16s} {t:9.2f} {(p[test] >= t).mean():10.2%} "
              f"{cost(p, test, t):15.0f}")
