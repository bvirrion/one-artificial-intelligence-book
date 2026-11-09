"""Weekend problem: rank the chapters, and see why so few steps are enough."""
import csv
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[4]


def load():
    with open(ROOT / "data/mathematics/math_links.csv", encoding="utf8") as f:
        rows = [(r["from"], r["to"]) for r in csv.DictReader(f)]
    names = sorted({x for row in rows for x in row})
    return names, rows


def link_matrix(names, rows):
    index = {name: i for i, name in enumerate(names)}
    n = len(names)
    out = np.zeros(n)
    for a, _ in rows:
        out[index[a]] += 1
    L = np.zeros((n, n))
    for a, b in rows:
        L[index[b], index[a]] = 1 / out[index[a]]
    return L


def pagerank(L, d=0.85, tol=1e-10, start=None):
    n = len(L)
    dangling = L.sum(axis=0) == 0
    r = np.full(n, 1 / n) if start is None else start
    for step in range(1, 200_000):
        new = d * (L @ r + r[dangling].sum() / n) + (1 - d) / n
        change = np.abs(new - r).sum()
        r = new
        if change < tol:
            return r, step
    raise RuntimeError("no convergence")


def google_matrix(L, d=0.85):
    n = len(L)
    dangling = L.sum(axis=0) == 0
    return d * np.where(dangling[None, :], 1 / n, L) + (1 - d) / n


def ranks_of(r):
    return np.argsort(np.argsort(-r))


if __name__ == "__main__":
    names, rows = load()
    L = link_matrix(names, rows)
    n = len(names)
    r, steps = pagerank(L)
    print("chapters", n, " links", len(rows), " steps", steps, " bound", round(np.log(1e-10) / np.log(0.85), 1))
    print("top 5:", [names[i] for i in np.argsort(-r)[:5]])
    print("bottom 3:", [names[i] for i in np.argsort(r)[:3]])

    values = np.sort(np.abs(np.linalg.eigvals(google_matrix(L))))[::-1]
    print("largest eigenvalue sizes of the jumping matrix:", values[:4].round(4))
    print("predicted steps from the second:", round(np.log(1e-10) / np.log(values[1]), 1))

    graph = nx.DiGraph(rows)
    parts = [c for c in nx.strongly_connected_components(graph) if len(c) > 1]
    print("strongly connected groups of more than one chapter:", len(parts))
    print("is it free of cycles:", nx.is_directed_acyclic_graph(graph))
    print("longest chain:", nx.dag_longest_path_length(graph))

    for size in (50, 170):
        ring = np.roll(np.eye(size), 1, axis=0)
        start = np.zeros(size)
        start[0] = 1.0
        print(f"a ring of {size}, starting on one page: steps {pagerank(ring, start=start)[1]}")

    rng = np.random.default_rng(0)
    low = pagerank(L, d=0.5)[0]
    print("rank correlation, d = 0.5 against 0.85:", np.corrcoef(ranks_of(r), ranks_of(low))[0, 1].round(4))
    print("same chapter at the top at d = 0.5:", names[low.argmax()])
    tops = []
    corr = []
    for _ in range(20):
        keep = rng.random(len(rows)) > 0.1
        kept = [row for row, k in zip(rows, keep, strict=True) if k]
        r2, _ = pagerank(link_matrix(names, kept))
        tops.append(names[r2.argmax()])
        corr.append(np.corrcoef(ranks_of(r), ranks_of(r2))[0, 1])
    print("drop 10% of links, 20 times: lowest correlation", round(min(corr), 4))
    print("top chapter stayed on top:", tops.count(names[r.argmax()]), "of 20")
