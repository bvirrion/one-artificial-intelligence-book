"""Exercise 1: explained variance of three critics on five targets, by the formula."""
import numpy as np

targets = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
for name, values in (("exact", targets), ("the mean", np.full(5, 3.0)), ("reversed", targets[::-1].copy()),
                     ("exact + 10", targets + 10)):
    ev = 1 - np.var(targets - values) / np.var(targets)
    print(f"{name:11s} explained variance {ev:6.2f}")
