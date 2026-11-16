"""Rows: ten chains of annealed Langevin on the digits after levels 1, 4, 7 and 10 (sigma 4, 0.86,
0.18, 0.04), then the same ten after the last denoising step, clamped to 0..1."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s11_digits import SIGMAS, sample, train_digits  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
SCALE, GAP, COLS = 6, 4, 10
model, g = train_digits(), torch.Generator().manual_seed(6)
x, kept = sample(model, 500, g, keep=(0, 3, 6, 9))
with torch.no_grad():
    clean = x + SIGMAS[-1] ** 2 * model(x, SIGMAS[-1].item())
rows = [k[:COLS] for k in kept] + [clean[:COLS]]
tile = 8 * SCALE
canvas = np.full((len(rows) * (tile + GAP) - GAP, COLS * (tile + GAP) - GAP), 255, dtype=np.uint8)
for r, row in enumerate(rows):
    for c, image in enumerate(row):
        pixels = (255 * (1 - image.view(8, 8).clamp(0, 1))).round().byte().numpy()
        y, x0 = r * (tile + GAP), c * (tile + GAP)
        canvas[y:y + tile, x0:x0 + tile] = np.kron(pixels, np.ones((SCALE, SCALE), dtype=np.uint8))
OUT.mkdir(parents=True, exist_ok=True)
Image.fromarray(canvas).save(OUT / "digits.png")
print("rows: after levels 1, 4, 7, 10; denoised")
