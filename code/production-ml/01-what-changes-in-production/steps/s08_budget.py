import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.shopworld import CATEGORIES, DEVICES, FEATURES, REGIONS, features, make_world

o = make_world(seed=0).orders
X, y = features(o), o.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
train = (o.day < 240).values
model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
late = o[o.day >= 270].head(2000)
booster = model.booster_
codes = {"device": DEVICES, "category": CATEGORIES, "region": REGIONS}


def as_row(payload):  # the categories as the codes the model was trained on
    return np.array([[codes[c].index(payload[c]) if c in codes else payload[c]
                      for c in FEATURES]], dtype=float)


paths = {"pandas row": lambda p: model.predict_proba(features(pd.DataFrame([p])))[0, 1],
         "numpy row": lambda p: booster.predict(as_row(p))[0]}
records = late[FEATURES].to_dict("records")
for name, score in paths.items():
    ms = []
    for payload in records:
        t0 = time.perf_counter()
        score(payload)
        ms.append(1e3 * (time.perf_counter() - t0))
    p50, p99 = np.percentile(ms, [50, 99])
    print(f"{name:10s}  p50 {p50:5.2f} ms  p99 {p99:5.2f} ms  "
          "(budget 50 ms for the whole checkout)")
same = max(abs(paths["pandas row"](r) - paths["numpy row"](r)) for r in records[:200])
print(f"largest difference between the two paths' scores on 200 orders: {same:.1e}")
