"""ijk against ikj on lab.cachesim's model of this laptop's caches, n = 128 (three matrices of
64 KiB, more than the 48 KiB L1): every load and store of the triple loop, in program order,
and the misses of each level per multiply-add. Counted, never timed."""
import numpy as np
from lab.cachesim import laptop

n, f = 128, 4
A, B, C = 0, n * n * f + 4096, 2 * (n * n * f + 4096)      # three arrays, a page apart


def trace(order):
    i, j, k = np.meshgrid(*[np.arange(n)] * 3, indexing="ij")
    loops = {"ijk": (i, j, k), "ikj": (i, k, j)}[order]
    i, j, k = (x.ravel() for x in loops)                       # in the order the loop runs
    a, b, c = A + (i * n + k) * f, B + (k * n + j) * f, C + (i * n + j) * f
    if order == "ijk":                                         # c[i][j] kept in a register
        return np.stack([a, b], 1).ravel(), np.zeros(2 * n**3, bool)
    return np.stack([a, b, c, c], 1).ravel(), np.tile([False, False, False, True], n**3)


for order in ("ijk", "ikj"):
    h = laptop()
    counts = h.run(*trace(order))
    l1, l2 = counts.levels["L1"], counts.levels["L2"]
    print(f"{order}: {counts.accesses / n**3:.0f} accesses per multiply-add; L1 misses"
          f" {l1.misses / n**3:.3f}, L2 misses {l2.misses / n**3:.4f} per multiply-add")
