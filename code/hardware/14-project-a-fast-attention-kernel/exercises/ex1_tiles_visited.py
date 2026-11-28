"""Block skipping, counted: of the (query tile, key tile) pairs of a causal attention, how many
does s03's loop visit, and how many of those need the mask, for square tiles of 32 and 64 and
for T from 128 to 4,096? Counted from the loop bounds, never run."""
from math import ceil

for b in (32, 64):
    for T in (128, 512, 1024, 4096):
        n = ceil(T / b)
        visited = sum(ceil(min((t + 1) * b, T) / b) for t in range(n))
        print(f"tiles {b}, T {T:4d}: {n * n:5d} pairs, {visited:5d} visited"
              f" ({visited / (n * n):.1%}), {n:3d} on the diagonal need the mask"
              f" ({n / visited:.1%} of those visited)")
