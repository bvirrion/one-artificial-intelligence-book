"""Why s07 packs: one 6 x 16 micro-kernel call over k = 256, reading A and B in place from n x n
matrices against reading them from packed panels, on lab.cachesim's model of the L1 (48 KiB,
12 ways, 64-byte lines). The six rows of A are n floats apart: at n = 1,024, 4 KiB apart.
Counted, never timed."""
import numpy as np
from lab.cachesim import laptop

MR, NR, KC = 6, 16, 256


def trace(n, packed):
    p, r, x = np.arange(KC)[:, None], np.arange(MR)[None, :], np.arange(NR)[None, :]
    if packed:                                         # panels of A and B, one after the other
        a, b = (p * MR + r) * 4, 2**22 + (p * NR + x) * 4
    else:                                              # A[r][p] and B[p][x] in place
        a, b = (r * n + p) * 4, 2**26 + (p * n + x) * 4
    return np.concatenate([a, b], 1).ravel()


for n in (1000, 1024, 2048):
    for packed in (False, True):
        addr = np.concatenate([trace(n, packed)] * 4)  # the same call four times: what is kept?
        c = laptop().run(addr, np.zeros(addr.size, bool))
        print(f"n {n:4d}, {'packed  ' if packed else 'in place'}: L1 misses"
              f" {c.levels['L1'].misses:5d} for {addr.size} reads")
