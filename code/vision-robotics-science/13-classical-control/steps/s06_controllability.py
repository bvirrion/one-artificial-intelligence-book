"""Controllability: the rank of [B, AB, ...]. The pendulum's torque reaches both of its
states. Two identical carts on one rail, both pushed by the same force, do not: the force
cannot change the gap between them, and the rank says so."""
import numpy as np
from controlkit import controllability, linearise
from lab.rl_control import swing

A, B = linearise(lambda x, u: swing(x, u[0])[0], [0.0, 0.0], [0.0])
C = controllability(A, B)
print(f"pendulum: rank {np.linalg.matrix_rank(C)} of {len(A)}, smallest singular value "
      f"{np.linalg.svd(C, compute_uv=False).min():.4f}")
dt = 0.05
cart = np.array([[1.0, dt], [0.0, 1.0]])               # position and speed of one cart
A2 = np.kron(np.eye(2), cart)
one, each = np.array([[0], [dt], [0], [dt]]), np.array([[0, 0], [dt, 0], [0, 0], [0, dt]])
for name, B2 in (("one force on both carts", one), ("a force on each cart", each)):
    print(f"{name}: rank {np.linalg.matrix_rank(controllability(A2, B2))} of {len(A2)}")
gap = np.array([1.0, 0.0, -1.0, 0.0])                  # x1 - x2, what one force cannot change
print(f"the gap x1 - x2 against [B, AB, ...] for one force: {gap @ controllability(A2, one)}")
