"""Exercise 1: the exact chance of a random hit, by simulation at 5 and 12 bits, against the union bound."""
import numpy as np
from _load import load

ns = load("s04_rare.py")
rng = np.random.default_rng(1)
for n in (5, 12):
    s, g = rng.integers(0, 2, (400_000, n)), rng.integers(0, 2, (400_000, n))
    keep = ~(s == g).all(1)
    s, g, hit = s[keep], g[keep], np.zeros(keep.sum(), bool)
    for _ in range(n):
        s[np.arange(len(s)), rng.integers(n, size=len(s))] ^= 1
        hit |= (s == g).all(1)
    bound = n / (2**n - 1)
    print(f"{n} bits: simulated {hit.mean():.5f} of {len(s):,}; exact {ns['hit_probability'](n):.5f}; "
          f"union bound n / (2^n - 1) = {bound:.5f}")
