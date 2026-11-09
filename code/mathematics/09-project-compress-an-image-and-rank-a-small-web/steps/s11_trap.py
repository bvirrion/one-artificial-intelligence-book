"""Pages 5 and 6 link only to each other: a spider trap."""
import numpy as np

links = {0: [1], 1: [2], 2: [0, 3], 3: [2, 4], 4: [2, 3, 5], 5: [6], 6: [5], 7: [5, 6]}


def link_matrix(links):
    n = len(links)
    L = np.zeros((n, n))
    for page, targets in links.items():
        for target in targets:
            L[target, page] = 1 / len(targets)
    return L


L = link_matrix(links)
r = np.full(8, 1 / 8)
for step in range(1, 301):
    r = L @ r
    if step in (10, 100, 300):
        print(f"step {step:3d}:", r.round(3), " total", r.sum().round(3))
