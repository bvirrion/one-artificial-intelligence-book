"""Ten starting noises on the digits, sampled by DDIM at 5, 10, 20, 50 and 1,000 calls; and
the classifier's sure share against calls for DDIM, eta 0 and 1. Ink is dark."""
import csv

import numpy as np
import torch
from _common import OUT
from lab.diffusion import ddim_grid
from PIL import Image
from s01_baseline import S
from s03_ddim import ddim
from s07_digits import digit_models

model, clf = digit_models()
noise = torch.randn(10, 64, generator=torch.Generator().manual_seed(5))
rows = [ddim(model, noise, ddim_grid(S.T, c), None) for c in (5, 10, 20, 50, 1000)]
SCALE, GAP = 6, 4
tile = 8 * SCALE
canvas = np.full((5 * (tile + GAP) - GAP, 10 * (tile + GAP) - GAP), 255, dtype=np.uint8)
for r, row in enumerate(rows):
    for c, image in enumerate(row):
        pixels = (255 * (1 - (image.view(8, 8) + 1) / 2).clamp(0, 1)).round().byte().numpy()
        top, left = r * (tile + GAP), c * (tile + GAP)
        canvas[top:top + tile, left:left + tile] = np.kron(pixels, np.ones((SCALE, SCALE), np.uint8))
Image.fromarray(canvas).save(OUT / "digits.png")
with open(OUT / "sure.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["calls", "eta0", "eta1"])
    for calls in (5, 10, 20, 50, 100, 200, 500, 1000):
        row = [calls]
        for eta in (0.0, 1.0):
            g = torch.Generator().manual_seed(1)
            x = ddim(model, torch.randn(700, 64, generator=g), ddim_grid(S.T, calls), g, eta)
            with torch.no_grad():
                sure = (clf(x).softmax(1).max(1).values > 0.9).double().mean()
            row.append(f"{float(sure):.4f}")
        w.writerow(row)
print("written")
