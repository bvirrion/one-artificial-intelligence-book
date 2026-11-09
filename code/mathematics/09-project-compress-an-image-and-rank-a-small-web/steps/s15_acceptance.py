"""A real link graph: the chapters of One Math Book, linked by the terms they use."""
import csv
from pathlib import Path

import networkx as nx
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

G = np.where(dangling[None, :], 1 / n, L)
direct = np.linalg.solve(np.eye(n) - d * G, np.full(n, (1 - d) / n))
print("largest gap to the direct solve:", np.abs(r - direct).max())

graph = nx.DiGraph()
graph.add_nodes_from(names)
graph.add_edges_from((row["from"], row["to"]) for row in rows)
theirs = nx.pagerank(graph, alpha=d, tol=1e-12, max_iter=1000)
print("largest gap to networkx:", max(abs(r[index[name]] - theirs[name]) for name in names))
print("sums to 1:", abs(r.sum() - 1) < 1e-9, " lowest:", r.min().round(6), " floor (1 - d) / n:", round((1 - d) / n, 6))
