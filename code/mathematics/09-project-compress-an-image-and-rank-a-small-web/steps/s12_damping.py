"""Both repairs: share a dangling page's rank with everyone, and jump with probability 1 - d."""
import numpy as np

webs = {
    "healthy": {0: [1], 1: [2], 2: [0, 3], 3: [2, 4], 4: [2, 3, 5], 5: [2, 6], 6: [5], 7: [5, 6]},
    "dangling": {0: [1], 1: [2], 2: [0, 3], 3: [2, 4], 4: [2, 3, 5], 5: [2, 6], 6: [], 7: [5, 6]},
    "trap": {0: [1], 1: [2], 2: [0, 3], 3: [2, 4], 4: [2, 3, 5], 5: [6], 6: [5], 7: [5, 6]},
}


def link_matrix(links):
    n = len(links)
    L = np.zeros((n, n))
    for page, targets in links.items():
        for target in targets:
            L[target, page] = 1 / len(targets)
    return L


def pagerank(L, d=0.85, tol=1e-10, max_steps=10_000):
    n = len(L)
    dangling = L.sum(axis=0) == 0
    r = np.full(n, 1 / n)
    for step in range(1, max_steps + 1):
        new = d * (L @ r + r[dangling].sum() / n) + (1 - d) / n
        change = np.abs(new - r).sum()
        r = new
        if change < tol:
            return r, step
    raise RuntimeError(f"no convergence in {max_steps} steps")


for name, links in webs.items():
    r, steps = pagerank(link_matrix(links))
    print(f"{name:9s} {steps:3d} steps, total {r.sum():.6f}, lowest {r.min():.4f}, (1 - d) / n = {0.15 / 8:.4f}")
    print("   ", r.round(3))
