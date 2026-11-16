"""The trained discriminator of s02 against p / (p + q), with both densities, on [-3.5, 3.5]."""
import csv
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_1d import MEAN, STD  # noqa: E402
from s02_optimal import frozen_fake, normal_pdf, optimum, train_discriminator  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
D = train_discriminator(frozen_fake)
x = torch.linspace(-3.5, 3.5, 141).unsqueeze(1)
with torch.no_grad():
    learned = torch.sigmoid(D(x))
with open(OUT / "optimal.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x", "learned", "optimum", "p", "q"])
    for row in zip(x[:, 0], learned[:, 0], optimum(x)[:, 0], normal_pdf(x, MEAN, STD)[:, 0],
                   normal_pdf(x, -1.0, 1.0)[:, 0], strict=True):
        w.writerow([f"{float(v):.4f}" for v in row])
print("largest gap", float((learned - optimum(x)).abs().max()))
