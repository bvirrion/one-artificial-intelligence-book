"""Exercise 5: k sweeps of evaluation per improvement. k = 1 is value iteration; a large k is policy iteration."""
import numpy as np
from common import functions

f = functions()
P, r = f["arrays"]()
again = P.copy()
for s in f["PRIZES"]:
    again[s, :, f["START"]] = 1.0
gamma = 0.99
star, _ = f["value_iteration"](again, r, gamma, tol=1e-11)


def modified(k):
    v, total, rounds = np.zeros(25), 0, 0
    while np.abs(v - star).max() >= 1e-6:
        q = r + gamma * again @ v
        pi = np.eye(4)[q.argmax(axis=1)]
        for _ in range(k):
            v = f["backup"](again, r, v, pi, gamma)
            total += 1
        rounds += 1
    return rounds, total


print("  k  improvements  sweeps")
for k in (1, 2, 5, 20, 100, 1000):
    rounds, total = modified(k)
    print(f"{k:4d} {rounds:12d} {total:8d}")
