"""The same product, two bracketings, very different work."""
import time

import numpy as np

n1, n2, n3, n4 = 200, 800, 200, 800


def cost(a, b, c):
    """Multiplications to multiply (a, b) by (b, c)."""
    return a * b * c


left = cost(n1, n2, n3) + cost(n1, n3, n4)
right = cost(n2, n3, n4) + cost(n1, n2, n4)
print(f"(AB)C: {left:,} multiplications")
print(f"A(BC): {right:,} multiplications")
print(f"ratio {right / left:.2f}")

rng = np.random.default_rng(6)
A, B, C = rng.normal(size=(n1, n2)), rng.normal(size=(n2, n3)), rng.normal(size=(n3, n4))
start = time.perf_counter()
one = (A @ B) @ C
t_left = time.perf_counter() - start
start = time.perf_counter()
two = A @ (B @ C)
t_right = time.perf_counter() - start
print("relative difference:", (np.abs(one - two).max() / np.abs(one).max()).round(12))
print(f"laptop: (AB)C {t_left:.3f} s, A(BC) {t_right:.3f} s, ratio {t_right / t_left:.1f}")
