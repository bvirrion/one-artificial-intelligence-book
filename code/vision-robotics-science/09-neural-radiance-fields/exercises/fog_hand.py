"""Exercise 1: uniform fog of density 0.5 per metre over 2 m, by hand and by compositing with
4, 8 and 64 steps; and two slabs of different densities one behind the other."""
import _load  # noqa: F401
import numpy as np

sigma, length = 0.5, 2.0
print(f"exact transmittance exp(-{sigma} x {length}) = {np.exp(-sigma * length):.6f}")
for n in (4, 8, 64):
    alpha = 1 - np.exp(-sigma * length / n)
    print(f"{n:2d} steps: product of (1 - alpha) = {np.prod(np.full(n, 1 - alpha)):.6f}")
s1, l1, s2, l2 = 0.5, 1.0, 2.0, 0.5
w1 = 1 - np.exp(-s1 * l1)
w2 = np.exp(-s1 * l1) * (1 - np.exp(-s2 * l2))
print(f"slabs 0.5 x 1 m then 2 x 0.5 m: weights {w1:.4f} and {w2:.4f}, background"
      f" {1 - w1 - w2:.4f} = exp(-1.5) = {np.exp(-1.5):.4f}")
