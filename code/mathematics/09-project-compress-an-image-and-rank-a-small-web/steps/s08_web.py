"""A web of eight pages, by hand: each column shares a page's vote among its links."""
import numpy as np

links = {0: [1], 1: [2], 2: [0, 3], 3: [2, 4], 4: [2, 3, 5], 5: [2, 6], 6: [5], 7: [5, 6]}


def link_matrix(links):
    n = len(links)
    L = np.zeros((n, n))
    for page, targets in links.items():
        for target in targets:
            L[target, page] = 1 / len(targets)
    return L


L = link_matrix(links)
print(L.round(2))
print("column sums:", L.sum(axis=0))
