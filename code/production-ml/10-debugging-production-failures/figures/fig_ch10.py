"""Chart data for chapter 10: the five tickets' monitor traces. Daily block rate with
amounts in cents from day 300 (ticket 1), region B's daily mean score with version 2
from day 300 (ticket 2), daily scoring p99 with the store stalled from day 300
(ticket 4); the matured AUC of 10-day windows (ticket 3); weekly fraud passed (ticket 5)."""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "exercises"))
import debugging as D  # noqa: E402
from lab.shopworld import inject  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

o, model, t = D.deploy()
cents = model.predict_proba(D.pipeline(inject(o, "cents", 300)))[:, 1]
v1, v2 = (model.predict_proba(D.pipeline(o, v))[:, 1] for v in (1, 2))
b = (o.region == "B").to_numpy()
with (OUT / "daily.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["day", "block_rate", "score_b", "p99"])
    for d in range(280, 321):
        r = D.days(o, d, d)
        ms = D.latency(d >= 300, n=3_000, seed=d)
        p99 = np.percentile(sum(ms.values()), 99)
        out.writerow([d, f"{100 * (cents[r] >= t).mean():.3f}",
                      f"{(v2 if d >= 300 else v1)[r & b].mean():.4f}", f"{p99:.2f}"])
o3, model3, _ = D.deploy(D.CONCEPT)
s3 = model3.predict_proba(D.pipeline(o3))[:, 1]
with (OUT / "auc.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["mid", "auc"])
    for lo in range(180, 270, 10):
        out.writerow([lo + 5, f"{D.measure(3, o3, s3, D.days(o3, lo, lo + 9), t):.4f}"])
with (OUT / "weekly.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["start", "passed"])
    for w in range(182, 273, 7):
        out.writerow([w, f"{D.measure(5, o, v1, D.days(o, w, w + 6), t):.0f}"])
