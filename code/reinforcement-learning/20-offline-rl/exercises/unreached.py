"""Exercise 1: which pairs (s, a) the eps-0 logger of s01 never tried, and why."""
import numpy as np
from _load import load

ns = load("s01_log.py")
env = ns["grid"]()
log, _ = ns["collect"](env, ns["logger"](0.0), 200, 0)
counts = np.zeros((env.n_states, 4), int)
for s, a, *_ in log:
    counts[s, a] += 1
free = [c for c in range(env.n_states) if c not in env.walls and c not in env.rewards]
visited = [c for c in free if counts[c].sum() > 0]
never = [divmod(c, 5) for c in free if c not in visited]
print(f"{len(free)} free cells, {len(visited)} visited; never visited: {never}")
print(f"right and down tried in every visited cell: {all(counts[c, 1] > 0 and counts[c, 2] > 0 for c in visited)}")
print(f"pairs seen {(counts > 0).sum()} = 2 x {len(visited)}; up and left never: {counts[:, [0, 3]].sum()} tries")
