"""Where the expert and the clone drive on one road, and the offsets each visits."""
import numpy as np
from common import load, write_rows

ns = load("s05_coverage")
states, actions = ns["record"](ns["expert"], range(40))
clone = ns["Clone"](states, actions)
road = next(r for r in range(100, 120) if ns["drive"](clone, r, 2000)[2])  # the first road the clone leaves
_, theirs, _ = ns["drive"](ns["expert"], road, 2000)
_, ours, _ = ns["drive"](clone, road, 2000)
write_rows("paths.csv", ["step", "expert", "clone"],
           [[t, theirs[t, 0], ours[t, 0] if t < len(ours) else float("nan")] for t in range(0, len(ours) + 10)])
clone_states = np.concatenate([ns["drive"](clone, r, 2000)[1] for r in range(100, 120)])
edges = np.geomspace(1e-4, 1, 25)  # |offset| in m, six bins a decade
expert_share = np.histogram(np.abs(states[:, 0]).clip(1e-4), edges)[0] / len(states)
clone_share = np.histogram(np.abs(clone_states[:, 0]).clip(1e-4), edges)[0] / len(clone_states)
write_rows("coverage.csv", ["left", "expert", "clone"],
           [[e, a, b] for e, a, b in zip(edges[:-1], expert_share, clone_share, strict=True)] + [[1.0, 0.0, 0.0]])
print("road", road, "clone leaves at", len(ours))
