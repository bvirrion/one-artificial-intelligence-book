"""Exercise 2: each size's best peak from a parabola in ln(peak) through its lowest run and two neighbours."""
import numpy as np
from lab.scaling import GRIDS, LADDER, run_point

for p in LADDER:
    pts = sorted((q.config().peak, run_point(q)["held_out"]) for q in GRIDS["peaks"] if q.name == p.name)
    i = min(max(int(np.argmin([v for _, v in pts])), 1), len(pts) - 2)
    x, y = np.log([a for a, _ in pts[i - 1:i + 2]]), [v for _, v in pts[i - 1:i + 2]]
    c2, c1, c0 = np.polyfit(x, y, 2)
    print(f"{p.name}: d {p.d}, best peak near {np.exp(-c1 / (2 * c2)):.2e}, loss there {c0 - c1**2 / (4 * c2):.4f}; "
          f"the recipe's peak {p.config().peak:.2e}")
