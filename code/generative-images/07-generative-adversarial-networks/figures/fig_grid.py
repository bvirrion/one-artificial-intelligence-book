"""Rows: untrained generators (kernel 3, kernel 4, resize + conv), the DCGAN at steps 500 and
2,000, and the final DCGAN; ten images each."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s08_dcgan import Z, generator, trained  # noqa: E402
from s09_checker import resize_generator  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
SCALE, GAP, COLS = 3, 3, 10
z = torch.randn(500, Z, generator=torch.Generator().manual_seed(4))
G, snaps, _ = trained()
with torch.no_grad():
    rows = [generator(3)(z)[:COLS], generator(4)(z)[:COLS], resize_generator()(z)[:COLS],
            snaps[0][:COLS], snaps[3][:COLS], G(z)[:COLS]]
tile = 28 * SCALE
canvas = np.full((len(rows) * (tile + GAP) - GAP, COLS * (tile + GAP) - GAP), 255, dtype=np.uint8)
for r, row in enumerate(rows):
    row = (row - row.min()) / (row.max() - row.min()) if r < 3 else row  # untrained: stretch
    for c, image in enumerate(row):
        pixels = (255 * (1 - image.view(28, 28).clamp(0, 1))).round().byte().numpy()
        y, x0 = r * (tile + GAP), c * (tile + GAP)
        canvas[y:y + tile, x0:x0 + tile] = np.kron(pixels, np.ones((SCALE, SCALE), dtype=np.uint8))
OUT.mkdir(parents=True, exist_ok=True)
Image.fromarray(canvas).save(OUT / "grid.png")
print("rows: untrained k3, k4, resize; DCGAN step 500, step 2000, final")
