"""Write the chart data of ch. 3: the block rate by the shop's hour of day for batch features, the served hour
and the full served vector (block_hour.csv), and the chance that a parity check of n logged requests sees a skew
that touches a share q of them (detect.csv)."""
import os
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.shopworld import FEATURES, OFFSET_HOURS, features, make_world

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figdata/production-ml/03-training-serving-skew"
OUT.mkdir(parents=True, exist_ok=True)
CHECKOUT = [c for c in FEATURES if c != "hour_local"]
COLS = CHECKOUT + ["hour_local", "hours_since_card_prev"]
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
os.environ["TZ"] = "UTC"
time.tzset()
o = make_world(seed=0).orders
y, amount = o.is_fraud.values, o.amount.values
X = features(o, CHECKOUT)
X["hour_local"] = (o.ts // 3600 + OFFSET_HOURS) % 24
X["hours_since_card_prev"] = o.groupby("card_id").ts.diff() / 3600
X = X[COLS]
last_seen, rows = {}, []
for order in o.to_dict("records"):  # the service as first deployed (s02)
    x = {c: order[c] for c in CHECKOUT}
    x["hour_local"] = datetime.fromtimestamp(order["ts"]).hour
    prev = last_seen.get(order["card_id"])
    x["hours_since_card_prev"] = (order["ts"] - prev) / 3600 if prev else 0.0
    rows.append(x)
    last_seen[order["card_id"]] = order["ts"]
S = features(pd.DataFrame(rows, index=o.index), COLS)
train, val, test = (o.day < 240).values, o.day.between(240, 269).values, (o.day >= 270).values


def cost(block, m):
    return 1000 * (25 * (block & (y[m] == 0)).sum() + (amount[m] + 15)[~block & (y[m] == 1)].sum()) / m.sum()


model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
pv = model.predict_proba(X[val])[:, 1]
grid = np.round(np.arange(0.02, 0.91, 0.02), 2)
t = grid[int(np.argmin([cost(pv >= g, val) for g in grid]))]
hour = X.hour_local.values[test]
blocks = {name: model.predict_proba(F[test])[:, 1] >= t
          for name, F in (("batch", X), ("served_hour", X.assign(hour_local=S.hour_local)), ("served_all", S))}
lines = ["hour,batch,served_hour,served_all"]
for h in range(24):
    lines.append(f"{h}," + ",".join(f"{100 * b[hour == h].mean():.3f}" for b in blocks.values()))
(OUT / "block_hour.csv").write_text("\n".join(lines) + "\n")

first = X.hours_since_card_prev.isna().values[test]
qs = {"gap": first.mean(), "decision": np.mean(blocks["served_all"] != blocks["batch"]),
      "evening_first": np.mean(first & ((hour >= 19) | (hour == 0)))}
lines = ["n," + ",".join(qs)]
for n in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]:
    lines.append(f"{n}," + ",".join(f"{1 - (1 - q) ** n:.4f}" for q in qs.values()))
(OUT / "detect.csv").write_text("\n".join(lines) + "\n")
