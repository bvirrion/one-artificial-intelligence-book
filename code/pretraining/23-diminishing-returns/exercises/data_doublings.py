"""Exercise: chapter 22's changes to the data, priced in doublings of compute at G3's run of 1,048,576 tokens."""
from lab.scaling import GRIDS, GridPoint, bootstrap_law, budget_of, marginal_value, pool, run_point

rows = pool() + [run_point(p) for p in GRIDS["next"]]
C = budget_of(run_point(GridPoint.tier("G3", 2**20, evals=(2**18, 2**19))))  # the core grid's run
per = {f: marginal_value(bootstrap_law(rows, f, n=200, seed=0), [C])[0] for f in ("hoffmann", "kaplan")}
print(f"C = {C:.3g}: a doubling buys {per['hoffmann']['gain']:.3f} (floor form) or {per['kaplan']['gain']:.3f}"
      " (Kaplan's)")
lines = open("../../22-data-size-and-data-quality/outputs/s04_junk.txt").read().splitlines()[2:]
costs = {f"{w[0]} {w[1]}": float(w[4]) for w in map(str.split, lines) if w[0] != "none"}
costs["eight passes"] = 0.093  # s02 of chapter 22: G3, eight passes over 131,072 unique tokens
for name, cost in costs.items():
    shown = " to ".join(f"{cost / per[f]['gain']:.2f}" for f in ("hoffmann", "kaplan"))
    print(f"{name:14s} costs {cost:.4f}: {shown} doublings")
