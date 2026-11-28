"""N:M structured sparsity patterns (N kept of every M): the storage of a 4,096 x 4,096 matrix of
2-byte values, with positions stored at 2 bits a value (log2 M rounded up, as the A100 stores
2:4) and at the minimum, log2 of the number of ways to choose N of M, against dense. Counted."""
import math

R = K = 4096
dense = 2 * R * K
for n, m in ((1, 4), (2, 4), (4, 8), (2, 8), (8, 16)):
    groups = R * K // m
    simple = n * math.ceil(math.log2(m))                 # bits of positions per group
    least = math.log2(math.comb(m, n))
    values = 2 * n * groups
    for name, bits in (("a position per value", simple), ("minimum", least)):
        total = values + bits * groups / 8
        print(f"{n}:{m} {name:20s}: {bits:5.2f} bits a group, {total / 2**20:5.2f} MiB,"
              f" {dense / total:4.2f} x smaller than dense")
