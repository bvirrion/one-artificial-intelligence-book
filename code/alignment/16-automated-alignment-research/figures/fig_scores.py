"""Figures of chapter 16: the explanation scores of every live feature, on the top and random
held-out positions and on every held-out position (scores.csv, one row per feature, and
hist.csv, counts in bins of 0.05). About a minute."""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from explain import Codes, explain, score  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "alignment" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
train, held = Codes("train"), Codes("val", seed=2)
rows = []
for j in range(1024):
    a = held.codes[:, j]
    if (a > 0).sum() < 20:
        continue
    rule, _ = explain(train.codes[:, j], train.cur, train.prev, ("token", "after", "pair"), 2000)
    rows.append((j, score(rule, a, held.cur, held.prev),
                 score(rule, a, held.cur, held.prev, "all")))
with open(OUT / "scores.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["feature", "sample", "every"])
    w.writerows([j, f"{s:.4f}", f"{e:.4f}"] for j, s, e in rows)
edges = np.linspace(-0.1, 1.0, 23)
sample, every = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
with open(OUT / "hist.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["left", "sample", "every"])
    hs, he = np.histogram(sample, edges)[0], np.histogram(every, edges)[0]
    w.writerows([f"{x:.2f}", s, e] for x, s, e in zip(edges[:-1], hs, he, strict=True))
print(len(rows), "features", np.median(sample).round(3), np.median(every).round(3),
      sample.min().round(3), every.min().round(3))
