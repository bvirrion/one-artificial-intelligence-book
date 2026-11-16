"""Score fields on a 17 x 17 grid over [-3, 3]^2: the exact score of the ring blurred by noise
0.1, and the network trained by denoising score matching at that level (s05). Arrows are
scaled to length 0.25; the norm is kept in its own column."""
import csv
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_true_score import RING  # noqa: E402
from s02_explicit import train  # noqa: E402
from s05_dsm import dsm  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
net = train(dsm(0.1))
xs = torch.linspace(-3, 3, 17)
pts = torch.stack(torch.meshgrid(xs, xs, indexing="xy"), -1).reshape(-1, 2)
with torch.no_grad():
    fields = [RING.convolved(0.1).score(pts), net(pts)]
with open(OUT / "fields.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x", "y", "u_true", "v_true", "n_true", "u_dsm", "v_dsm", "n_dsm"])
    for i, (a, b) in enumerate(pts.tolist()):
        row = [f"{a:.3f}", f"{b:.3f}"]
        for s in fields:
            n = s[i].norm().item()
            row += [f"{0.25 * s[i, 0] / n:.4f}", f"{0.25 * s[i, 1] / n:.4f}", f"{n:.3f}"]
        w.writerow(row)
print("fields: exact and DSM at sigma 0.1, unit arrows of length 0.25")
