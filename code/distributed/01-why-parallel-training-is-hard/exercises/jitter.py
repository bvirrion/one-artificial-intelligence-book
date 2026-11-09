"""Exercise 8: the expected step time when every step waits for the slowest of P workers with random times."""
import math

import numpy as np

MU, SIGMA, TRIALS = 1.0, 0.05, 2000
rng = np.random.default_rng(1)
print("    P  simulated E[max]  mu + sigma sqrt(2 ln P)  efficiency")
for world in (1, 2, 4, 16, 64, 256, 1024):
    times = rng.normal(MU, SIGMA, size=(TRIALS, world))
    slowest = times.max(axis=1).mean()
    approx = MU + SIGMA * math.sqrt(2 * math.log(world))
    print(f"{world:>5}  {slowest:16.4f}  {approx:23.4f}  {MU / slowest:10.3f}")
