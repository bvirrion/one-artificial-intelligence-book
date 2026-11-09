"""The maze log's visit counts per cell, and the greedy paths of cloning and CQL from the top left corner."""
import numpy as np
from common import load, write_rows

ns = load("s11_maze")
rng = np.random.default_rng(0)
corner, goal = ns["collect"]((0, 0), ns["to_corner"], 60, rng), ns["collect"]((3, 3), ns["to_goal"], 20, rng)
log = corner + goal
counts = ns["tables"](log)[5].sum(1)
cells = [[c, 6 - r, int(counts[7 * r + c])] for r in range(7) for c in range(7)]
write_rows("maze_counts.csv", ["col", "row", "visits"], cells)
clone = ns["tables"](log)[5] + 1e-9 * rng.random((49, 4))
for label, table in (("clone", clone), ("cql", ns["fitted_q"](log, alpha=1.0))):
    env, path = ns["maze"]((0, 0)), []
    s, done = env.reset(), False
    path.append(s)
    while not done:
        s, _, terminated, truncated, _ = env.step(int(table[s].argmax()))
        path.append(s)
        done = terminated or truncated
    write_rows(f"maze_{label}.csv", ["col", "row"], [[p % 7, 6 - p // 7] for p in path])
    print(f"{label}: {len(path) - 1} steps, ends at {divmod(path[-1], 7)}")
