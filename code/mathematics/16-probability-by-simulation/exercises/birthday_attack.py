"""The first collision among N equally likely values: when does it come, and what does it mean for a hash?"""
import hashlib
import math

import numpy as np


def first_collision(n_values, rng):
    seen = set()
    draws = 0
    while True:
        batch = rng.integers(n_values, size=4096).tolist()
        for value in batch:
            draws += 1
            if value in seen:
                return draws
            seen.add(value)


def probability(k, n_values):
    return 1 - math.exp(-k * (k - 1) / (2 * n_values))


def hash_collision(bits, seed=0):
    seen = set()
    i = 0
    while True:
        digest = hashlib.sha256(f"document {seed} {i}".encode()).digest()
        value = int.from_bytes(digest[:8], "big") >> (64 - bits)
        i += 1
        if value in seen:
            return i
        seen.add(value)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("     N   runs   median draws   median / sqrt(N)   mean / sqrt(N)")
    for exponent, runs in ((16, 2000), (24, 1000), (32, 100)):
        n_values = 2 ** exponent
        draws = [first_collision(n_values, rng) for _ in range(runs)]
        median, mean = np.median(draws), np.mean(draws)
        root = math.sqrt(n_values)
        print(f"  2^{exponent}  {runs:>5}  {median:>13.0f}  {median / root:>17.3f}  {mean / root:>15.3f}")
    print("sqrt(2 ln 2) =", round(math.sqrt(2 * math.log(2)), 3), " sqrt(pi / 2) =", round(math.sqrt(math.pi / 2), 3))
    print("SHA-256 cut to 32 bits, median over 40 runs:", np.median([hash_collision(32, s) for s in range(40)]))
    print("read at N = 2^64, not run:")
    print(f"  median first collision: {1.1774 * 2 ** 32:.3g} documents")
    for k in (10 ** 6, 10 ** 8, 10 ** 9, 10 ** 10):
        print(f"  {k:>12} documents: P(a collision) {probability(k, 2 ** 64):.3g}")
