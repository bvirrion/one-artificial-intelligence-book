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


def steps_at(d, tol=1e-10):
    r = np.full(n, 1 / n)
    for step in range(1, 100_000):
        new = d * (L @ r + r[dangling].sum() / n) + (1 - d) / n
        change = np.abs(new - r).sum()
        r = new
        if change < tol:
            return step
    return None


print(f"{'d':>6}{'bound':>9}{'measured':>10}")
for d in (0.5, 0.7, 0.85, 0.9, 0.95, 0.99):
    print(f"{d:6.2f}{np.log(1e-10) / np.log(d):9.1f}{steps_at(d):10d}")
