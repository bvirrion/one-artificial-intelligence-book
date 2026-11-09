"""Exercise 1: the paths of 6 moves by return, and the 20 that arrive in exactly 5 moves."""
import numpy as np
from _load import load

ns = load("s01_paths.py")
P, R, start, goal = ns["grid"]()
sequences, returns = ns["paths"](P, R, start, 6)
five = sequences[returns == -5]
values, counts = np.unique(returns, return_counts=True)
print("paths by return:", ", ".join(f"{v:.0f}: {c}" for v, c in zip(values, counts, strict=True)))
names = np.array(list("URDL"))
arrive = sorted({"".join(names[s[:5]]) for s in five})
print(f"{len(arrive)} ways to arrive in exactly 5 moves, times 4 last moves = {4 * len(arrive)}: {arrive}")
