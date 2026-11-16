"""Rows: ten test digits; ten buffer chains; ten 20-step chains from noise; the test digits with
noise of sd 0.2; the same after 20 steps down the energy."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.images import load_digits  # noqa: E402
from s10_digits import descend, train_digits  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
SCALE, GAP, COLS = 6, 4, 10
E, buffer = train_digits()
x_test, g = load_digits()[2][:COLS], torch.Generator().manual_seed(1)
noisy = (x_test + 0.2 * torch.randn(x_test.shape, generator=g)).clamp(0, 1)
rows = [x_test, buffer[:COLS], descend(E, torch.rand(COLS, 1, 8, 8, generator=g), g=g), noisy,
        descend(E, noisy, k=20, noise=0.0)]
tile = 8 * SCALE
canvas = np.full((len(rows) * (tile + GAP) - GAP, COLS * (tile + GAP) - GAP), 255, dtype=np.uint8)
for r, row in enumerate(rows):
    for c, image in enumerate(row):
        pixels = (255 * (1 - image.view(8, 8).clamp(0, 1))).round().byte().numpy()
        y, x0 = r * (tile + GAP), c * (tile + GAP)
        canvas[y:y + tile, x0:x0 + tile] = np.kron(pixels, np.ones((SCALE, SCALE), dtype=np.uint8))
OUT.mkdir(parents=True, exist_ok=True)
Image.fromarray(canvas).save(OUT / "digits.png")
print("rows: test; buffer; 20 steps from noise; noisy (sd 0.2); after 20 descent steps")
