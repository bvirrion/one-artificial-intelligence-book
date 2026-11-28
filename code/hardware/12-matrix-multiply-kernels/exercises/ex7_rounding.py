"""How far float32 products land from the exact one, for random normal matrices: the naive
order (one running float32 sum per element), a running sum in blocks of 256 added to C at the
end of each block as s07 does, and numpy's BLAS, each against float64, n = 64 to 2,048. The
error is in units of the float32 epsilon times the size of the terms, sqrt(n)."""
import numpy as np

EPS = np.finfo(np.float32).eps
for n in (64, 256, 1024, 2048):
    g = np.random.default_rng(n)
    a, b = (g.standard_normal((n, n), dtype=np.float32) for _ in range(2))
    rows = slice(0, 8)                                  # eight rows of C are enough
    exact = a[rows].astype(np.float64) @ b.astype(np.float64)
    naive = np.zeros((8, n), np.float32)
    for k in range(n):                                  # one rank-1 update at a time
        naive += a[rows, k:k + 1] * b[k]
    blocks = np.zeros((8, n), np.float32)
    for k0 in range(0, n, 256):                         # s07's order: a running sum per block
        part = np.zeros((8, n), np.float32)
        for k in range(k0, min(k0 + 256, n)):
            part += a[rows, k:k + 1] * b[k]
        blocks += part
    blas = (a @ b)[rows]
    scale = EPS * np.sqrt(n)
    print(f"n {n:4d}: largest error / (eps sqrt n): sequential"
          f" {np.abs(naive - exact).max() / scale:5.2f}, blocks of 256"
          f" {np.abs(blocks - exact).max() / scale:5.2f},"
          f" BLAS {np.abs(blas - exact).max() / scale:5.2f}")
