"""Exercise 7: the optimism of picking the lowest of k noisy estimates, from theory and by simulation on the checkpoints
of the run past its best: k checkpoints whose true losses are equal, each measured with noise of spread s, give a
measured minimum about s times the expected largest of k standard normal draws below the truth."""
import numpy as np
from _step import run

ns = run("s08_pick.py", stop="rng = np.random")
L, full = ns["L"], ns["full"]
rng = np.random.default_rng(1)
top = {k: np.max(rng.standard_normal((100_000, k)), axis=1).mean() for k in (2, 5, 20)}
print("expected largest of k standard normals: " + ", ".join(f"k = {k} {v:.3f}" for k, v in top.items()))
near = np.argsort(full)[:5]  # the five best checkpoints, whose true losses are within 0.06
for n in (16, 64, 256):
    s = L[near].std(1).mean() / np.sqrt(n)
    print(f"{n:4d} windows: spread of one checkpoint's estimate {s:.4f}; if the five were equal, optimism "
          f"{top[5] * s:.4f}")
