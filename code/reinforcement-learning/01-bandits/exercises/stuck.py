"""Exercise 6: how often does ``greedy, 1 pull each'' abandon the best arm for good?"""
import numpy as np
from common import functions

f = functions()
rng = np.random.default_rng(6)
for arms in (np.array([0.5] + [0.45] * 9), np.array([0.6, 0.5]), np.array([0.9] + [0.1] * 9)):
    runs = 2000
    means = np.tile(arms, (runs, 1))
    chosen, _ = f["play"](means, f["greedy"], 20_000, rng, initial=2.0)
    late = chosen[:, -1000:] == arms.argmax()
    stuck = (late.mean(axis=1) == 0).mean()
    gap = (arms.max() - np.sort(arms)[-2])
    print(f"means {arms[:2]}..., {len(arms)} arms: on another arm for all of the last 1000 pulls: "
          f"{stuck:.3f} of runs; regret per pull, last 1000: "
          f"{(arms.max() - arms[chosen[:, -1000:]]).mean():.4f}; gap {gap:.2f}")
