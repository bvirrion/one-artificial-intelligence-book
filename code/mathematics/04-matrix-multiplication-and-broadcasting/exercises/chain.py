"""Weekend problem: the matrix chain. Costs, the best bracketing, and the chain ending in a vector."""
import time
from functools import cache

import numpy as np


def brute(dims):
    """Cheapest and dearest cost of multiplying the chain, trying every bracketing."""
    def go(i, j):
        if j - i == 1:
            return [0]
        return [left + right + dims[i] * dims[k] * dims[j]
                for k in range(i + 1, j)
                for left in go(i, k) for right in go(k, j)]
    costs = go(0, len(dims) - 1)
    return min(costs), max(costs), len(costs)


def best(dims):
    """The same minimum, by remembering the answer for each stretch of the chain."""
    @cache
    def go(i, j):
        if j - i == 1:
            return 0
        return min(go(i, k) + go(k, j) + dims[i] * dims[k] * dims[j] for k in range(i + 1, j))
    return go(0, len(dims) - 1)


def greedy(dims):
    """Repeatedly do the cheapest single multiplication available."""
    dims = list(dims)
    total = 0
    while len(dims) > 2:
        k = min(range(1, len(dims) - 1), key=lambda t: dims[t - 1] * dims[t] * dims[t + 1])
        total += dims[k - 1] * dims[k] * dims[k + 1]
        del dims[k]
    return total


def right_to_left(dims):
    total = 0
    for i in range(len(dims) - 3, -1, -1):
        total += dims[i] * dims[i + 1] * dims[-1]
    return total


def left_to_right(dims):
    total = 0
    for i in range(1, len(dims) - 1):
        total += dims[0] * dims[i] * dims[i + 1]
    return total


if __name__ == "__main__":
    print("three matrices (10,100),(100,5),(5,50):", brute((10, 100, 5, 50)))
    print("number of bracketings for 2 to 7 matrices:", [brute((2,) * (k + 1))[2] for k in range(2, 8)])
    agree = 0
    rng = np.random.default_rng(0)
    gap = None
    for _ in range(300):
        dims = tuple(int(v) for v in rng.integers(1, 30, size=int(rng.integers(3, 8))))
        low, _, _ = brute(dims)
        agree += best(dims) == low
        if greedy(dims) > low and (gap is None or len(dims) < len(gap)):
            gap = dims
    print("memoised answer equals brute force:", agree, "of 300")
    print("smallest case found where greedy loses:", gap, greedy(gap), "against", best(gap))
    n, k = 1000, 10
    dims = (n,) * (k + 1) + (1,)
    print("chain of 10 square matrices, n = 1000, then a vector")
    print(f"  right to left {right_to_left(dims):,}")
    print(f"  left to right {left_to_right(dims):,}")
    print(f"  ratio {left_to_right(dims) / right_to_left(dims):.1f}")
    print(f"  best by memo {best(dims):,}")
    print("row vector on the left: best", f"{best((1,) + (n,) * (k + 1)):,}")
    tricky = (1, 1000, 2, 1)
    print("tricky chain", tricky, "right to left", right_to_left(tricky), "best", best(tricky))

    rng = np.random.default_rng(1)
    n, k = 400, 6
    mats = list(rng.normal(size=(k, n, n)) / np.sqrt(n))
    v = rng.normal(size=n)
    start = time.perf_counter()
    a = v
    for M in reversed(mats):
        a = M @ a
    t_right = time.perf_counter() - start
    start = time.perf_counter()
    P = mats[0]
    for M in mats[1:]:
        P = P @ M
    b = P @ v
    t_left = time.perf_counter() - start
    print("relative gap between the two answers:", float(np.abs(a - b).max() / np.abs(a).max()) < 1e-9)
    print(f"laptop, n = 400, k = 6: right to left {t_right:.5f} s, left to right {t_left:.3f} s")
    print("predicted ratio:", left_to_right((n,) * (k + 1) + (1,)) / right_to_left((n,) * (k + 1) + (1,)))
