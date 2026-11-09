"""Data for the charts: five runs on a curve and a bowl, two dual functions, maximum entropy."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s01_five_starts import bowl, bumpy, descend  # noqa: E402
from s10_maxent import max_entropy  # noqa: E402
from s11_dual import dual as convex_dual  # noqa: E402
from s12_gap import dual as gap_dual  # noqa: E402

grid = np.linspace(-5, 5, 401)
np.savetxt(OUT / "curves.csv", np.column_stack([grid, bumpy(grid)[0], bowl(grid)[0]]), delimiter=",",
           header="x,bumpy,bowl", comments="", fmt="%.5f")
starts = np.array([-4.0, -2.0, 0.0, 2.0, 4.0])
for name, function in (("bumpy", bumpy), ("bowl", bowl)):
    ends = np.array([descend(function, x0) for x0 in starts])
    np.savetxt(OUT / f"runs_{name}.csv", np.column_stack([starts, function(starts)[0], ends, function(ends)[0]]),
               delimiter=",", header="x0,f0,x1,f1", comments="", fmt="%.5f")

mus = np.linspace(0, 3, 121)
np.savetxt(OUT / "dual_convex.csv", np.column_stack([mus, [convex_dual(m) for m in mus]]), delimiter=",",
           header="mu,g", comments="", fmt="%.5f")
mus = np.linspace(0, 1.2, 121)
np.savetxt(OUT / "dual_gap.csv", np.column_stack([mus, [gap_dual(m)[0] for m in mus]]), delimiter=",",
           header="mu,g", comments="", fmt="%.5f")

with open(OUT / "maxent.csv", "w") as out:
    out.write("face,m25,m35,m45\n")
    columns = [max_entropy(mean)[1] for mean in (2.5, 3.5, 4.5)]
    for face in range(6):
        out.write(f"{face + 1}," + ",".join(f"{c[face]:.5f}" for c in columns) + "\n")
print("ok")
