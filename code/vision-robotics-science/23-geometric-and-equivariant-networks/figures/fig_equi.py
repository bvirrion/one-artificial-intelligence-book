"""Figure data for chapter 23: the MLP's change under rotation against its training size,
with and without rotated copies (gap.csv); the three learning curves (curves.csv); and the
conformer of s09 and its nudged copy, each in its own canonical frame (flip_a.csv, flip_b.csv).
Every model is cached by the steps."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import canon  # noqa: E402
import equitests  # noqa: E402
import mol3d  # noqa: E402
import nets3d  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
SIZES = (100, 1_000, 10_000)


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


types, pos, energy, _ = mol3d.sample(500, 1)
rows, curves = [], []
with torch.no_grad():
    for n in SIZES:
        change = [equitests.rotation_change(nets3d.train("mlp", n, augment=a), types, pos)
                  for a in (False, True)]
        rows.append([n] + [f"{c:.3f}" for c in change])
        errors = [(nets3d.train(k, n, augment=k == "mlp")(types, pos) - energy).abs().mean()
                  for k in ("mlp", "distance", "egnn")]
        curves.append([n] + [f"{e:.3f}" for e in errors])
write("gap.csv", ["n", "plain", "augmented"], rows)
write("curves.csv", ["n", "mlp", "distance", "egnn"], curves)

types, pos, _, _ = mol3d.sample(1000, 0)                   # as s09_canonical.py
k = int(canon.skews(pos).abs().min(1).values.argmin())
rng = np.random.default_rng(0)
nudged = pos[k] + torch.tensor(rng.normal(0, 0.01, (8, 3)), dtype=torch.float32)
for name, p in (("flip_a.csv", pos[k]), ("flip_b.csv", nudged)):
    c = canon.canonical(p[None])[0]
    write(name, ["x", "y", "z"], [[f"{v:.3f}" for v in atom] for atom in c.tolist()])
