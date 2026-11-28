"""Exercise 4: the transposes of exercise 3, naive and in tiles of 8, 16 and 32, counted on the laptop's L1 and L2
for a 512 by 512 matrix: one read and one write an element; a dirty line that leaves L1 is a write-back."""
import numpy as np
from lab.cachesim import laptop

N = 512
A, T = 0, N * N * 4 + 4096                 # the two arrays' base addresses, a page apart


def trace(B):
    if B == 0:
        i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
        i, j = i.ravel(), j.ravel()
    else:
        ii, jj, di, dj = np.meshgrid(np.arange(0, N, B), np.arange(0, N, B), np.arange(B), np.arange(B), indexing="ij")
        i, j = (ii + di).ravel(), (jj + dj).ravel()
    addresses = np.empty(2 * i.size, np.int64)
    addresses[0::2] = A + (i * N + j) * 4     # read a[i][j]
    addresses[1::2] = T + (j * N + i) * 4     # write t[j][i]
    writes = np.zeros(addresses.size, bool)
    writes[1::2] = True
    return addresses, writes


for B in (0, 8, 16, 32):
    c = laptop(2).run(*trace(B))
    name = "naive" if B == 0 else f"tiles of {B}"
    print(f"{name:11s} L1 misses {c['L1'].misses / (N * N):.3f} an element, L1 write-backs "
          f"{c['L1'].writebacks / (N * N):.3f}, L2 misses {c['L2'].misses / (N * N):.3f}")
