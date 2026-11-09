"""Figures: the margin from a run, three gammas, distance concentration, fit time parsed from the captured output."""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "steps"))
OUT = ROOT.parents[2] / "figdata/classical-ml/11-kernels-and-support-vector-machines"
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402
from s03_concentration import ratio  # noqa: E402
from s04_hinge import clouds  # noqa: E402
from s05_smo_core import smo, weights  # noqa: E402
from s10_rings import decision, rbf, rings  # noqa: E402


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow([round(float(v), 4) for v in row])


X, y = clouds()
alpha, b, _ = smo(X @ X.T, y, C=1.0)
w = weights(alpha, y, X)
write("neg.csv", ["x", "y"], X[y < 0])
write("pos.csv", ["x", "y"], X[y > 0])
write("sv.csv", ["x", "y"], X[alpha > 1e-6])
for name, level in (("line0", 0.0), ("lineplus", 1.0), ("lineminus", -1.0)):
    xs = np.array([-3.0, 3.0])
    write(f"{name}.csv", ["x", "y"], np.c_[xs, (level - b - w[0] * xs) / w[1]])

X, y, _, _ = rings(noise=0.15)
axis = np.linspace(-1.6, 1.6, 65)
gx, gy = np.meshgrid(axis, axis)
grid = np.c_[gx.ravel(), gy.ravel()]
write("rneg.csv", ["x", "y"], X[y < 0])
write("rpos.csv", ["x", "y"], X[y > 0])
for gamma in (0.1, 10.0, 1000.0):
    alpha, b, _ = smo(rbf(X, X, gamma), y, 1.0)
    side = np.sign(decision(alpha, b, y, rbf(grid, X, gamma)))
    write(f"gamma_{gamma:g}.csv", ["x", "y", "side"], np.c_[grid, side])

write("concentration.csv", ["d", "ratio"], [(d, ratio(d)) for d in (2, 5, 10, 20, 50, 100, 200, 500, 1000)])
text = (ROOT / "outputs/s15_cost.txt").read_text(encoding="utf8")
rows = re.findall(r"^\s*(\d+)\s+[\d.]+ GB\s+([\d.]+)$", text, re.M)
write("cost.csv", ["n", "seconds"], rows)
