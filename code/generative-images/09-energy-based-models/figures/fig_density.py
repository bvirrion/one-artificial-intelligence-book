"""The density exp(-E) / Z of three trained energies on a 61 x 61 grid over [-3, 3]^2 (CD-10,
PCD-10, short-run), and the short-run model's chains of 20 and 2,000 steps (600 points each)."""
import csv
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_energy import grid  # noqa: E402
from s03_langevin import langevin  # noqa: E402
from s06_cd import contrastive, model_score, train  # noqa: E402
from s08_pcd import persistent  # noqa: E402
from s09_short_run import short_run  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
models = [train(contrastive), train(persistent()), train(short_run())]
pts, _ = grid(3.0, 61)
with torch.no_grad():
    dens = [torch.softmax(-m(pts), 0) * 61 * 61 / 36 for m in models]
with open(OUT / "density.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x", "y", "cd", "pcd", "short"])
    for i, (a, b) in enumerate(pts.tolist()):
        w.writerow([f"{a:.2f}", f"{b:.2f}"] + [f"{d[i]:.5f}" for d in dens])
g = torch.Generator().manual_seed(2)
start = 6 * torch.rand(4000, 2, generator=g) - 3
with open(OUT / "short.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["panel", "x", "y"])
    for p, n in enumerate((20, 2000)):
        x = langevin(model_score(models[2]), start, 0.005, n, g)
        w.writerows([p, f"{a:.4f}", f"{b:.4f}"] for a, b in x[:600].tolist())
print("densities (per unit area) for CD, PCD, short-run; short-run chains of 20 and 2,000 steps")
