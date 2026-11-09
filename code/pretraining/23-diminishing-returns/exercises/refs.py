"""Exercise: how much the half-way projection depends on which finished run is the reference."""
import numpy as np
from lab.scaling import GRIDS, project_final, run_point

runs = [run_point(p) for p in GRIDS["core"] + GRIDS["seeds"] if p.tokens == 2**22]
for ref in runs:
    errors = []
    for r in runs:
        if r is ref or r["name"] == ref["name"]:
            continue
        half = {t: v for t, v in r["curve"].items() if int(t) <= r["tokens_seen"] // 2}
        errors.append(project_final(half, r["tokens_seen"], ref) - r["held_out"])
    print(f"reference {ref['name']} seed {ref['point']['seed']}: {len(errors)} runs of other sizes, "
          f"mean {np.mean(errors):+.3f}, worst {max(errors, key=abs):+.3f}")
