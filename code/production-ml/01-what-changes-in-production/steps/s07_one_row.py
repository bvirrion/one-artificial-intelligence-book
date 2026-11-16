import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.shopworld import FEATURES, features, make_world

o = make_world(seed=0).orders
X, y = features(o), o.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
train = (o.day < 240).values
model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
late = o[o.day >= 270].head(2000)

t0 = time.perf_counter()
model.predict_proba(features(late))  # the notebook's way: 2,000 orders in one call
batch = (time.perf_counter() - t0) / len(late)

calls = []
for payload in late[FEATURES].to_dict("records"):  # checkout's way: one order per call
    t0 = time.perf_counter()
    model.predict_proba(features(pd.DataFrame([payload])))
    calls.append(time.perf_counter() - t0)
print(f"batch: {1e3 * batch:.3f} ms per order")
print(f"one row at a time: {1e3 * np.mean(calls):.2f} ms per order, "
      f"{np.mean(calls) / batch:.0f} times the batch cost")
