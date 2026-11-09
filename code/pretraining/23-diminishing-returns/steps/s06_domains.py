import numpy as np
from lab.scaling import C1, GRIDS, isoflop_minimum, run_point

BUDGETS = (("budget", C1), ("budget4", 4 * C1), ("budget16", 16 * C1))
runs = {name: [run_point(p) for p in GRIDS[name]] for name, _ in BUDGETS}
seeds = [run_point(p) for p in GRIDS["budget_seeds"]]  # G1, d40h2N2 and G2 at the first budget, seeds 2 and 3
DOMAINS = list(runs["budget"][0]["by_domain"]) + ["all"]


def score(r, domain):
    return r["held_out"] if domain == "all" else r["by_domain"][domain]


def minimum(rows, C, domain):
    return isoflop_minimum([{**r, "held_out": score(r, domain)} for r in rows], C)[2]


print(f"{'domain':10s}" + "".join(f"{c:>9.3g}" for _, c in BUDGETS) + f"{'first 2':>9s}{'next 2':>9s}{'seeds':>8s}")
for d in DOMAINS:
    m = [minimum(runs[name], C, d) for name, C in BUDGETS]
    near = [r for r in runs["budget"] if r["name"] in ("G1", "d40h2N2", "G2")]
    spread = np.std([minimum([r for r in near + seeds if r["point"]["seed"] == s], C1, d) for s in (1, 2, 3)],
                    ddof=1)
    print(f"{d:10s}" + "".join(f"{v:9.3f}" for v in m) + f"{(m[0] - m[1]) / 2:9.3f}{(m[1] - m[2]) / 2:9.3f}"
          f"{spread:8.3f}")
print("columns: each budget's optimum from the parabola (budgets in counted FLOPs); loss a doubling over its first"
      " two doublings and the next two; spread of the first optimum over three seeds")
