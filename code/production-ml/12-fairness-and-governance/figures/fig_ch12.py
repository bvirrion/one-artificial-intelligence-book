"""Chart data for chapter 12: FPR, TPR and precision by region under the three rules
(s04), the reliability table by region (s05), and the width of a TPR interval against
the number of frauds in the group, with region B and district C marked (s08)."""
import contextlib
import csv
import io
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)


def run(step):
    """A step's namespace after it ran, its printing swallowed."""
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / f"{step}.py"))


S = run("s05_calibration")
test, region, y, p = S["test"], S["region"], S["y"], S["p"]
rules = {"one": S["block"], "parity": S["per_region"](S["parity"]),
         "odds": S["randomised"](S["odds"])}
with (OUT / "rules.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["rule", "fpr_A", "fpr_B", "tpr_A", "tpr_B", "ppv_A", "ppv_B"])
    for name, block in rules.items():
        a, b = (S["rates"](block, test & (region == r)) for r in ("A", "B"))
        out.writerow([name, f"{100 * a[1]:.3f}", f"{100 * b[1]:.3f}", f"{100 * a[2]:.2f}",
                      f"{100 * b[2]:.2f}", f"{100 * a[3]:.2f}", f"{100 * b[3]:.2f}"])
BINS = S["BINS"]
with (OUT / "reliability.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["bin", "score_A", "fraud_A", "n_A", "score_B", "fraud_B", "n_B"])
    for k, (lo, hi) in enumerate(zip(BINS[:-1], BINS[1:], strict=True)):
        row = [k]
        for r in ("A", "B"):
            m = test & (region == r) & (p >= lo) & (p < hi)
            row += [f"{p[m].mean():.4f}", f"{y[m].mean():.4f}", int(m.sum())]
        out.writerow(row)
G = run("s08_small_group")
tpr = G["interval"](G["block"], G["groups"]["region B"])[0][2]
with (OUT / "width.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["frauds", "half"])
    for n in np.unique(np.round(np.geomspace(20, 3000, 60))).astype(int):
        out.writerow([n, f"{100 * 1.96 * np.sqrt(tpr * (1 - tpr) / n):.2f}"])
with (OUT / "groups.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["group", "frauds", "half"])
    for name, rows in G["groups"].items():
        _, (lo, hi) = G["interval"](G["block"], rows)
        out.writerow([name.split()[1], int((y & rows).sum()), f"{100 * (hi[2] - lo[2]) / 2:.2f}"])
