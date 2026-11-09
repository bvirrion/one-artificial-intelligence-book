"""A real link graph: the chapters of One Math Book, linked by the terms they use."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
with open(ROOT / "data/mathematics/math_links.csv", encoding="utf8") as f:
    rows = list(csv.DictReader(f))
names = sorted({row["from"] for row in rows} | {row["to"] for row in rows})
index = {name: i for i, name in enumerate(names)}
n = len(names)
out_degree = np.zeros(n)
for row in rows:
    out_degree[index[row["from"]]] += 1
L = np.zeros((n, n))
for row in rows:
    L[index[row["to"]], index[row["from"]]] = 1 / out_degree[index[row["from"]]]
print("chapters:", n, " links:", len(rows), " with no links out:", int((out_degree == 0).sum()))

dangling = out_degree == 0
r = np.full(n, 1 / n)
d = 0.85
steps, change = 0, 1.0
while change >= 1e-10:
    new = d * (L @ r + r[dangling].sum() / n) + (1 - d) / n
    change = np.abs(new - r).sum()
    r = new
    steps += 1
print("steps to 1e-10:", steps, " total:", r.sum().round(9))
for i in np.argsort(-r)[:8]:
    print(f"{r[i]:.4f}  {names[i]}")

in_degree = np.count_nonzero(L, axis=1)
order = np.argsort(-r)
print("position by rank, in-degree, name:")
for place, i in enumerate(order[:8], start=1):
    print(f"{place:3d} {in_degree[i]:4d}  {names[i]}")
print("most linked-to chapters:", np.sort(in_degree)[::-1][:8])
ranks = np.argsort(np.argsort(-r))
by_links = np.argsort(np.argsort(-in_degree))
print("rank correlation with in-degree:", np.corrcoef(ranks, by_links)[0, 1].round(3))
