"""Eight test images, then reconstructions and prior samples at three betas: one PNG grid."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_ae_recall import fashion  # noqa: E402
from s05_train import trained  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
SCALE, GAP = 3, 3
_, _, vx, _ = fashion()
rows = [vx[:8]]
for beta in (0.1, 1.0, 4.0):
    model, _ = trained(beta)
    with torch.no_grad():
        rows += [model.reconstruct(vx[:8]), model.generate(8, torch.Generator().manual_seed(1))]
tile = 28 * SCALE
canvas = np.full((7 * (tile + GAP) - GAP, 8 * (tile + GAP) - GAP), 255, dtype=np.uint8)
for r, row in enumerate(rows):
    for c, image in enumerate(row):
        pixels = (255 * (1 - image.view(28, 28).clamp(0, 1))).round().byte().numpy()
        y, x = r * (tile + GAP), c * (tile + GAP)
        canvas[y:y + tile, x:x + tile] = np.kron(pixels, np.ones((SCALE, SCALE), dtype=np.uint8))
OUT.mkdir(parents=True, exist_ok=True)
Image.fromarray(canvas).save(OUT / "grid.png")
