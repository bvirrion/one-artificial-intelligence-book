"""Exercise 2: the simulated launch run with five seeds: how much its gain moves."""
import numpy as np
from moviekit import upto

s = upto("s07_launch", "runs = {")
gains = []
for seed in range(5):
    pc, sc = (s.launch(o, seed=seed)[0].sum(axis=0) for o in s.orders.values())
    gains.append(sc.mean() - pc.mean())
    print(f"seed {seed}: popularity {pc.mean():.2f}, system {sc.mean():.2f}, "
          f"gain {gains[-1]:+.3f}")
print(f"spread of the gain over seeds: sd {np.std(gains, ddof=1):.3f}")
