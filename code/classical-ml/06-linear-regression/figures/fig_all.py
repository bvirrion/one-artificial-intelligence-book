"""The chapter's four charts: scatter with two fits, residuals, coverage, and the bootstrap of a coefficient."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_rentals import make_rentals  # noqa: E402
from s03_scores import fit, split  # noqa: E402
from s04_residuals import binned  # noqa: E402
from s06_more import NAMES, design  # noqa: E402
from s09_coverage import coverage  # noqa: E402

OUT = ROOT / "figdata/classical-ml/06-linear-regression"
OUT.mkdir(parents=True, exist_ok=True)
table = make_rentals()
temp, count = table["temp"], table["count"]
with open(OUT / "scatter.csv", "w") as f:
    f.write("temp,count\n")
    for a, b in list(zip(temp, count, strict=True))[::2]:
        f.write(f"{a:.3f},{b:.0f}\n")
line = fit(np.column_stack([np.ones_like(temp), temp]), count)
curve = fit(np.column_stack([np.ones_like(temp), temp, temp**2]), count)
grid = np.linspace(temp.min(), temp.max(), 60)
with open(OUT / "fits.csv", "w") as f:
    f.write("temp,line,curve\n")
    for g in grid:
        f.write(f"{g:.3f},{line[0] + line[1] * g:.0f},{curve[0] + curve[1] * g + curve[2] * g**2:.0f}\n")
train, test = split(len(count))
X1 = np.column_stack([np.ones_like(temp), temp])
X2 = np.column_stack([np.ones_like(temp), temp, temp**2])
r1 = binned(temp[test], count[test] - X1[test] @ fit(X1[train], count[train]))
r2 = binned(temp[test], count[test] - X2[test] @ fit(X2[train], count[train]))
with open(OUT / "residuals.csv", "w") as f:
    f.write("temp,line,square\n")
    for (a, b), (_, c) in zip(r1, r2, strict=True):
        f.write(f"{a + 0.06:.3f},{b:.0f},{c:.0f}\n")
with open(OUT / "coverage.csv", "w") as f:
    f.write("nominal,measured\n")
    levels = ((0.5, 0.674), (0.6, 0.842), (0.7, 1.036), (0.8, 1.282), (0.9, 1.645), (0.95, 1.960), (0.99, 2.576))
    for nominal, z in levels:
        f.write(f"{nominal},{coverage(z):.3f}\n")
X = design(table)
wide = np.column_stack([X, table["feel"]])
rng = np.random.default_rng(9)
slot = NAMES.index("temp")
narrow, broad = [], []
for _ in range(400):
    pick = rng.integers(0, len(count), len(count))
    narrow.append(fit(X[pick], count[pick])[slot])
    broad.append(fit(wide[pick], count[pick])[slot])
edges = np.arange(-12000, 22001, 2000)
a, _ = np.histogram(narrow, edges)
b, _ = np.histogram(broad, edges)
with open(OUT / "bootstrap.csv", "w") as f:
    f.write("left,without,with\n")
    for left, u, v in zip(edges[:-1], a, b, strict=True):
        f.write(f"{left + 1000},{u},{v}\n")
print("share of resamples with a negative temp coefficient, with feel:", np.mean(np.array(broad) < 0))
print("range without", int(min(narrow)), int(max(narrow)), "with", int(min(broad)), int(max(broad)))
