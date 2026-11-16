"""Rows of ten: test images; the GAN of s08; the planted templates of s09. Ink is dark."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.genzoo import fashion_classifier  # noqa: E402
from lab.images import load_fashion  # noqa: E402
from s08_images import models  # noqa: E402
from s09_hidden import templates  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
SCALE, GAP, COLS = 2, 4, 10
tx, ty, _, _ = load_fashion()
found = models(200)
plant = templates(tx, ty, fashion_classifier(), 200, torch.Generator().manual_seed(3))
rows = [found["test images"][:COLS], found["GAN"][:COLS], plant[:COLS]]
tile = 28 * SCALE
canvas = np.full((len(rows) * (tile + GAP) - GAP, COLS * (tile + GAP) - GAP), 255, dtype=np.uint8)
for r, row in enumerate(rows):
    for c, image in enumerate(row):
        pixels = (255 * (1 - image.view(28, 28).clamp(0, 1))).round().byte().numpy()
        y, x0 = r * (tile + GAP), c * (tile + GAP)
        canvas[y:y + tile, x0:x0 + tile] = np.kron(pixels, np.ones((SCALE, SCALE), dtype=np.uint8))
OUT.mkdir(parents=True, exist_ok=True)
Image.fromarray(canvas).save(OUT / "images.png")
print("rows: test images, GAN, templates")
