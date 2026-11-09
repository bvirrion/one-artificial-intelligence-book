"""Exercise 6: how much rank a page can buy by adding pages that link to it."""
import numpy as np


def rank_of_target(extra, d=0.85):
    links = {0: [1], 1: [2], 2: [0, 3], 3: [2, 4], 4: [2, 3, 5], 5: [2, 6], 6: [5], 7: [5, 6]}
    for i in range(extra):
        links[8 + i] = [7]
    n = len(links)
    L = np.zeros((n, n))
    for page, targets in links.items():
        for target in targets:
            L[target, page] = 1 / len(targets)
    r = np.linalg.solve(np.eye(n) - d * L, np.full(n, (1 - d) / n))
    return r[7], (1 - d) / n * (1 + d * extra), np.argsort(np.argsort(-r))[7] + 1


if __name__ == "__main__":
    print(f"{'pages added':>12}{'rank of page 7':>16}{'formula':>10}{'place':>7}")
    for extra in (0, 1, 5, 20, 100):
        value, formula, place = rank_of_target(extra)
        print(f"{extra:12d}{value:16.4f}{formula:10.4f}{place:7d}")
