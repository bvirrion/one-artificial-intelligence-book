"""Why CSR loses at moderate sparsity, counted for s09's 4,096 x 8,192 float32 matrix: the bytes
each kernel streams from memory, and the instructions in its inner loop per element of W
(dense: two 8-wide multiply-adds and four loads per 16 elements; CSR: per nonzero, a value, an
index, a load of x at that index and a scalar multiply-add). Then the loads of x in s09's CSR
order for 16 rows at 50 % sparsity, on lab.cachesim's model of this laptop: x takes 32 KiB and
fits in L1. Counted, never timed."""
import numpy as np
from lab.cachesim import laptop

R, K = 4096, 8192
dense_bytes = 4 * R * K
for sparsity in (0.5, 0.75, 0.9, 0.95, 0.99):
    nnz = (1 - sparsity) * R * K
    csr_bytes = 8 * nnz + 8 * (R + 1)                 # value + index each, and the row starts
    print(f"sparsity {sparsity:4.0%}: bytes CSR / dense {csr_bytes / dense_bytes:4.2f},"
          f" instructions CSR / dense {4 * nnz / (6 / 16 * R * K):5.2f}")
g = np.random.default_rng(0)
rows = [np.flatnonzero(g.random(K) >= 0.5) for _ in range(16)]
col = np.concatenate(rows)
n = np.arange(col.size)
X, VAL, COL = 0, 2**24, 2**25                        # x, then s09's two streamed arrays
addr = np.stack([VAL + 4 * n, COL + 4 * n, X + 4 * col], 1).ravel()
misses = laptop().run(addr, np.zeros(addr.size, bool)).levels["L1"].misses
print(f"{addr.size:,} loads for {col.size:,} nonzeros: L1 misses {misses:,},"
      f" distinct lines {np.unique(addr // 64).size:,}")
