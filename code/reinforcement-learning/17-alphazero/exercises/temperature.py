"""Exercise 2: the move distribution pi(a) proportional to N(a)^(1/tau) for visit counts 12, 6, 4, 2."""
import numpy as np

visits = np.array([12, 6, 4, 2], dtype=float)
for tau in (2.0, 1.0, 0.5, 0.25):
    pi = visits ** (1 / tau) / (visits ** (1 / tau)).sum()
    print(f"tau {tau:4.2f}: " + " ".join(f"{x:.3f}" for x in pi))
print("tau -> 0: 1.000 0.000 0.000 0.000")
