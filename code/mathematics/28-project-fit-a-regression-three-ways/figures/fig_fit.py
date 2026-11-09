"""Data for the charts: Filip and its certified curve, the digits table, and SGD on Longley against passes."""
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s01_fitters import digits, fit_normal  # noqa: E402
from s02_sgd import fit_sgd  # noqa: E402
from s04_nist import DATA, load  # noqa: E402
from s15_report import table  # noqa: E402

# Filip: the 82 points, the certified polynomial evaluated exactly, and the normal equations' polynomial.
certified, y, p = load("Filip")
np.savetxt(OUT / "filip_points.csv", np.column_stack([p[:, 0], y]), delimiter=",", header="x,y", comments="",
           fmt="%.6f")
words = [line.split() for line in (DATA / "Filip.dat").read_text().splitlines()]
exact_b = [Fraction(w[1]) for w in words if w and w[0][0] == "B" and w[0][1:].isdigit()]
normal_b = fit_normal(np.vander(p[:, 0], 11, increasing=True), y)
grid = np.linspace(p[:, 0].min(), p[:, 0].max(), 241)
curve = []
for g in grid:
    value, gx = Fraction(0), Fraction(float(g))
    for b in reversed(exact_b):
        value = value * gx + b
    curve.append(float(value))
normal = np.polynomial.polynomial.polyval(grid, normal_b)
np.savetxt(OUT / "filip_curves.csv", np.column_stack([grid, curve, normal]), delimiter=",",
           header="x,certified,normal", comments="", fmt="%.6f")

# The digits table of s15, one row per problem, one column per fitter.
digits_table = table()
names = ["easy", "Longley", "Longley scaled", "Filip", "Filip scaled"]
with (OUT / "digits.csv").open("w") as f:
    f.write("problem," + ",".join(digits_table) + "\n")
    for i in range(1, 5):                               # the easy problem is checked against lstsq, not NIST
        f.write(f"{i}," + ",".join(f"{row[i]:.2f}" for row in digits_table.values()) + "\n")
(OUT / "digits_labels.txt").write_text("\n".join(names[1:]) + "\n")

# SGD on standardised Longley: digits against passes, three runs.
certified, y, p = load("Longley")
mean, spread = p.mean(axis=0), p.std(axis=0)
z = np.column_stack([np.ones(16), (p - mean) / spread])
top = np.linalg.eigvalsh(2 * z.T @ z / 16)[-1]
checkpoints = np.unique(np.round(np.geomspace(10, 200_000, 60)).astype(int))
columns = [checkpoints]
for rate, batch in ((1.5, 16), (0.5, 4), (0.1, 4)):
    record = []
    fit_sgd(z, y, rate=rate / top, epochs=200_000, batch=batch, record=record)
    columns.append([digits(np.concatenate([[b[0] - (b[1:] / spread) @ mean], b[1:] / spread]), certified)
                    for b in (record[c - 1] for c in checkpoints)])
np.savetxt(OUT / "sgd_longley.csv", np.column_stack(columns), delimiter=",",
           header="passes,full,b4fast,b4slow", comments="", fmt="%.4f")
