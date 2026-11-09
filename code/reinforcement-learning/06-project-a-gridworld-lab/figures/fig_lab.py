"""Write the chapter's chart data: gap against moves, bugged policies, and shaped policies."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "reinforcement-learning" / HERE.name
f = {}
exec((HERE / "steps" / "s11_report.py").read_text(encoding="utf8").split('\n\nprint("grid     sweeps')[0], f)
g = {}
exec((HERE / "steps" / "s10_shaping.py").read_text(encoding="utf8").split('\n\nGOALS = {"cliff"')[0], g)
b = {}
exec((HERE / "steps" / "s08_reward_bugs.py").read_text(encoding="utf8").split("\n\ngamma = 0.9\ntruth")[0], b)
METHODS = ("mc", "sarsa", "q", "expected")
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))


def table(name, header, rows):
    lines = [",".join(header)] + [",".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in row) for row in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def gaps(name, env, gamma, top, every):
    ruler = f["Ruler"](env, gamma)
    grid = list(range(every, top + 1, every))
    columns = {}
    for method in METHODS:
        runs = []
        for seed in range(20):
            rows = f["track"](env, method, seed, gamma, ruler)
            at = np.searchsorted([m for m, _ in rows], grid, side="right") - 1
            runs.append([rows[i][1] if i >= 0 else ruler(np.zeros((env.n_states, 4))) for i in at])
        columns[method] = np.median(runs, axis=0)
        if method == "q":
            columns["q_low"], columns["q_high"] = np.percentile(runs, 25, axis=0), np.percentile(runs, 75, axis=0)
    rows = [(m, *(float(c[i]) for c in columns.values())) for i, m in enumerate(grid)]
    table(f"gap_{name}.csv", ["moves", *columns], rows)


def arrows(name, env, q):
    """One arrow per live cell, in the direction of its greedy action."""
    ends = set(env.rewards) | env.walls | set(env.traps)
    rows = []
    for s in range(env.n_states):
        if s not in ends:
            dr, dc = MOVES[int(np.argmax(q[s]))]
            rows.append((s % env.cols - 0.35 * dc, s // env.cols - 0.35 * dr, 0.7 * dc, 0.7 * dr))
    table(f"{name}.csv", ["x", "y", "u", "v"], rows)


OUT.mkdir(parents=True, exist_ok=True)
grids = f["grids"]()
gaps("cliff", *grids["cliff"], 100000, 1000)
gaps("lake", *grids["lake"], 8000, 250)
truth = b["GridWorld"](**b["LEDGE"])
for label, cls in (("correct", b["GridWorld"]), ("leaving", b["PaidOnLeaving"]), ("sign", b["WrongSign"])):
    arrows(f"bug_{label}", truth, b["train"](cls(**b["LEDGE"]), "q", 0, 0.9)[0])
env, gamma = g["grids"]()["prizes"]
arrows("shape_none", env, g["solve"](env, gamma)[0])
arrows("shape_closer", env, g["solve"](g["Shaped"](env, g["closer_bonus"](env, 24)), gamma)[0])
arrows("shape_potential", env, g["solve"](g["Shaped"](env, g["potential_bonus"](env, 24, gamma)[0]), gamma)[0])
