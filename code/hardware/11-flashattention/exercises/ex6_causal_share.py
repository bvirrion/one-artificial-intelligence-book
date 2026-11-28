"""The share of tiles a causal kernel visits, n(n + 1) / 2 of n^2 for n tiles a side, and the
share it masks, against the number of tiles, T = 4,096, square tiles of 16 to 4,096."""
for b in (16, 64, 128, 512, 4096):
    n = 4096 // b
    visited = n * (n + 1) // 2
    print(f"tiles of {b:4d}: n = {n:3d}, visited {visited / n**2:6.1%},"
          f" masked {n / n**2:6.1%} of all tiles, 1/2 + 1/2n = {0.5 + 0.5 / n:6.1%}")
