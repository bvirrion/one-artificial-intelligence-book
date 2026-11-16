"""Eight test images, their reconstructions by the four variants, and sixteen prior samples."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s05_train import fashion  # noqa: E402
from s10_compare import variants  # noqa: E402
from s11_prior import trained_prior  # noqa: E402
from s12_sample import sample  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
SCALE, GAP = 3, 3
x = fashion()[1][:8]
rows = [x]
with torch.no_grad():
    rows += [model(x)[0] for model, _ in variants().values()]
    model, prior = trained_prior()
    drawn = model.decode(sample(prior, 16, torch.Generator().manual_seed(2)))
rows += [drawn[:8], drawn[8:]]
tile = 28 * SCALE
canvas = np.full((len(rows) * (tile + GAP) - GAP, 8 * (tile + GAP) - GAP), 255, dtype=np.uint8)
for r, row in enumerate(rows):
    for c, image in enumerate(row):
        pixels = (255 * (1 - image.view(28, 28).clamp(0, 1))).round().byte().numpy()
        y, x0 = r * (tile + GAP), c * (tile + GAP)
        canvas[y:y + tile, x0:x0 + tile] = np.kron(pixels, np.ones((SCALE, SCALE), dtype=np.uint8))
OUT.mkdir(parents=True, exist_ok=True)
Image.fromarray(canvas).save(OUT / "grid.png")
