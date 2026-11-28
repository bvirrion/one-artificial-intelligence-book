"""Decoding with s03's grid: one new query against a cache of T keys, for 4 heads of 32 and
query tiles of 32. Counted from the grid: the programs that run, the share of their query rows
that are real, and the bytes of K and V read; then the same with the keys split into S chunks,
each chunk's partial O and L written and combined by a second pass. Counted, never run."""
heads, d, block_m, size = 4, 32, 32, 4
for T in (1024, 8192, 65536):
    kv = heads * 2 * T * d * size
    print(f"T {T:5d}: s03's grid runs {heads} programs, 1 row of {block_m} real"
          f" ({1 / block_m:.1%}); K and V {kv / 2**20:6.2f} MiB, read once")
    for S in (8, 32):
        extra = heads * S * (d + 1) * size * 2            # partial O and L, written and read
        print(f"         split into {S:2d}: {heads * S:3d} programs, extra traffic"
              f" {extra / 2**10:5.2f} KiB ({extra / kv:.3%} of K and V)")
