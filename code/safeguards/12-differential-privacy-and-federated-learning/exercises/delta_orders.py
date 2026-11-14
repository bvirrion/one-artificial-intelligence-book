"""Exercise 4: the accountant's epsilon for s07's run (noise 1) with other deltas; and, for other noise multipliers,
the best order, and what the accountant would give if it tried only orders 2 to 8."""
import math

from lab.dp import rdp_epsilon

Q, STEPS = 64 / 1437, math.ceil(30 * 1437 / 64)
for delta in (1e-3, 1e-5, 1e-7, 1e-9):
    eps, order = rdp_epsilon(Q, 1.0, STEPS, delta)
    print(f"delta {delta:g}: epsilon {eps:.2f} at order {order}")
for sigma in (0.5, 2.0, 4.0, 8.0):
    eps, order = rdp_epsilon(Q, sigma, STEPS, 1e-5)
    small, _ = rdp_epsilon(Q, sigma, STEPS, 1e-5, orders=range(2, 9))
    print(f"noise {sigma}: epsilon {eps:.2f} at order {order}; with orders 2-8 only, {small:.2f}")
