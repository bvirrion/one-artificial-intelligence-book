import numpy as np
from lab.scaling import GridPoint, run_point

TOKENS = 2**18  # 256 updates, the small-data region of ch. 18
runs = {t: [run_point(GridPoint.tier(t, TOKENS, seed=s)) for s in (1, 2, 3)] for t in ("G1", "G2", "G3")}
domains = list(runs["G1"][0]["by_domain"])
print(f"{'domain':10s}" + "".join(f"{t:>16s}" for t in runs))
for d in domains + ["all"]:
    cells = []
    for rs in runs.values():
        v = [r["held_out"] if d == "all" else r["by_domain"][d] for r in rs]
        cells.append(f"{np.mean(v):.4f} ({np.std(v, ddof=1):.4f})")
    print(f"{d:10s}" + "".join(f"{c:>16s}" for c in cells))
