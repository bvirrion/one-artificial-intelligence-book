"""Exercise 3: the shortest path in the four rooms, and the steps a shortest-path policy takes under the noise."""
from collections import deque

import numpy as np
from _load import load

ns = load("s09_discount.py")
dist, frontier = {ns["GOAL"]: 0}, deque([ns["GOAL"]])
while frontier:  # moves are reversible, so a search from the goal gives every cell's distance to it
    t = frontier.popleft()
    for a in range(4):
        s = ns["step"](t, a)
        if s not in dist:
            dist[s] = dist[t] + 1
            frontier.append(s)
policy = {s: min(range(4), key=lambda a, s=s: dist[ns["step"](s, a)]) for s in dist}
rng, lengths = np.random.default_rng(0), []
for _ in range(5000):
    s, k = ns["START"], 0
    while s != ns["GOAL"]:
        s, k = ns["act"](s, policy[s], rng), k + 1
    lengths.append(k)
lengths = np.array(lengths)
print(f"shortest path {dist[ns['START']]} steps; under the noise, mean {lengths.mean():.1f} steps, "
      f"mean of 0.9^(steps - 1) {np.mean(0.9 ** (lengths - 1)):.3f}")
print(f"0.404 = 0.9^{np.log(0.404) / np.log(0.9):.1f}; 0.040 = 0.9^{np.log(0.040) / np.log(0.9):.1f}; "
      f"0.037 = 0.9^{np.log(0.037) / np.log(0.9):.1f}")
