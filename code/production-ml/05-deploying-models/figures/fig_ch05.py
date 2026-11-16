"""Write the chart data of ch. 5: production and shadow scores on the replayed week, every disagreement and a
sample of agreements (shadow.csv), and the days a canary must run to see a stated loss, by canary share
(canary_days.csv)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
from deploy import o, per_order_cost, scores, y  # noqa: E402

ROOT = HERE.parents[2]
OUT = ROOT / "figdata/production-ml/05-deploying-models"
OUT.mkdir(parents=True, exist_ok=True)
p1, m1 = scores([])
p2, m2 = scores(["card_orders_24h"])
week = o.day.between(300, 306).to_numpy()
b1, b2 = p1 >= m1["threshold"], p2 >= m2["threshold"]
frame = pd.DataFrame({"production": p1, "shadow": p2, "fraud": y,
                      "kind": np.select([b1 & b2, b1 & ~b2, b2 & ~b1], ["both", "production", "shadow"], "none")})
frame = frame[week]
keep = (frame.kind != "none") | (np.random.default_rng(0).random(len(frame)) < 0.12)
frame = frame[keep].copy()
frame["code"] = frame.kind.map({"none": 0, "both": 1, "shadow": 2, "production": 3})  # pgfplots filters numbers
frame[["production", "shadow"]] = frame[["production", "shadow"]].clip(lower=1e-4).round(5)
frame.to_csv(OUT / "shadow.csv", index=False)
test = (o.day >= 270).to_numpy()
c1, c2 = per_order_cost(p1, test, m1["threshold"]), per_order_cost(p2, test, m2["threshold"])
s1, s2, daily = c1.std(ddof=1), c2.std(ddof=1), test.sum() / o.day[test].nunique()
rows = []
for share in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
    row = {"share": share}
    for loss in (0.25, 0.5, 1.0):
        row[f"loss{int(1000 * loss)}"] = round(2.8 ** 2 * (s2 ** 2 / share + s1 ** 2 / (1 - share))
                                               / loss ** 2 / daily, 2)
    rows.append(row)
pd.DataFrame(rows).to_csv(OUT / "canary_days.csv", index=False)
print(frame.kind.value_counts().to_dict(), m1["threshold"], m2["threshold"])
print(pd.DataFrame(rows).to_string(index=False))
