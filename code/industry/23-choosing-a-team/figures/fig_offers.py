"""Write chapter 23's figure data: value received by month of leaving for both offers (grant price,
and B in cash), and the four-year value at each percentile of the generated paths, for A, B, and B
with the liquidity assumptions of s05."""
import contextlib
import csv
import io
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/industry" / HERE.name


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


s3, s4, s5 = step("s03_by_month.py"), step("s04_price_paths.py"), step("s05_liquidity.py")
OUT.mkdir(parents=True, exist_ok=True)
a, b = s3["offers"].values()
with (OUT / "by_month.csv").open("w", encoding="utf8", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["month", "a", "b", "b_cash"])
    for m in range(0, 49):
        w.writerow([m] + [round(x / 1000, 1) for x in (s3["received"](a, m), s3["received"](b, m),
                                                       s3["received"](b, m, cash=True))])
with (OUT / "percentiles.csv").open("w", encoding="utf8", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["pct", "a", "b", "b_liquidity"])
    series = [s4["total"]["A public"], s4["total"]["B private"], s5["total"]]
    for p in range(1, 100):
        w.writerow([p] + [round(float(np.percentile(x, p)) / 1000, 1) for x in series])
