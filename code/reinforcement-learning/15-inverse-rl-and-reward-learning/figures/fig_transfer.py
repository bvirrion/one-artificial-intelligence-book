"""Map 1, unseen in the demonstrations: its terrain, and the paths of the learned-reward planner and of the clone
from a few starting cells."""
import numpy as np
from common import load, write_rows

ns = load("s05_transfer")
SIZE, NEXT, HORIZON = ns["SIZE"], ns["NEXT"], ns["HORIZON"]
terrain = ns["make_map"](0)
phi = ns["features"](terrain)
starts = np.random.default_rng(0).choice(SIZE * SIZE - 1, 20, replace=False)
demos = ns["demonstrate"](phi @ ns["TRUE_W"], starts)
*_, (_, w, _) = ns["maxent_irl"](demos, phi, starts)
cloned = ns["clone"](terrain, demos)
new = ns["make_map"](1)
cells = [[c, SIZE - 1 - r, new[r, c]] for r in range(SIZE) for c in range(SIZE)]
write_rows("terrain.csv", ["x", "y", "terrain"], cells)
for name, act in (("reward", ns["planner"](ns["features"](new) @ w)), ("clone", cloned)):
    rows = []
    for s in (0, 7, 56, 27):  # the four corners but the goal's, and one cell near the middle
        for t in range(HORIZON):
            r, c = divmod(s, SIZE)
            rows.append([c, SIZE - 1 - r])
            if s == SIZE * SIZE - 1:
                break
            s = NEXT[s, act(new, t, s)]
        rows.append(["nan", "nan"])
    write_rows(f"paths_{name}.csv", ["x", "y"], rows)
    if name == "clone":  # where the clone's walks end without reaching the goal
        ends = [rows[k - 1] for k, row in enumerate(rows) if row[0] == "nan" and rows[k - 1] != [SIZE - 1, 0]]
        write_rows("clone_stuck.csv", ["x", "y"], ends)
