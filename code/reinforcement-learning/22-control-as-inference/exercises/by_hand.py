"""Exercise 3: the last step's soft values at alpha = 1, and the policy one step from the goal."""
import numpy as np
from _load import load

ns = load("s05_underflow.py")
P, R, start, goal = ns["grid"]()
V1 = ns["soft_vi"](P, R, 1)[0]
V2, policies = ns["soft_vi"](P, R, 2)
before = ns["COLS"] + 3  # (1, 3), one move from the goal
print(f"one step left: V(goal) = {V1[goal]:.4f} = log 4 = {np.log(4):.4f}; V(1, 3) = {V1[before]:.4f} = -1 + log 4")
Q = np.round(R[before] + P[before] @ V1, 4)
print(f"two steps left, at (1, 3): Q = {Q}; policy {np.round(policies[0][before], 4)}")
