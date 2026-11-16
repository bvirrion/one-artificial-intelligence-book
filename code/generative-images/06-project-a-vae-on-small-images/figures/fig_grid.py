"""Ten test images; at beta 0.25 and 4: their rebuilds, prior samples and fitted-mixture samples."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.genzoo import fashion_vae  # noqa: E402
from s01_acceptance import data  # noqa: E402
from s08_ex_post import fitted_prior, mixture_samples  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
SCALE, GAP, COLS = 3, 3, 10
_, test, _ = data()
rows = [test[:COLS]]
for beta in (0.25, 4.0):
    model = fashion_vae(beta)
    with torch.no_grad():
        rows.append(model.reconstruct(test[:COLS]))
        rows.append(model.generate(COLS, torch.Generator().manual_seed(7), 28))
    rows.append(mixture_samples(model, fitted_prior(model))[:COLS])
tile = 28 * SCALE
canvas = np.full((len(rows) * (tile + GAP) - GAP, COLS * (tile + GAP) - GAP), 255, dtype=np.uint8)
for r, row in enumerate(rows):
    for c, image in enumerate(row):
        pixels = (255 * (1 - image.view(28, 28).clamp(0, 1))).round().byte().numpy()
        y, x0 = r * (tile + GAP), c * (tile + GAP)
        canvas[y:y + tile, x0:x0 + tile] = np.kron(pixels, np.ones((SCALE, SCALE), dtype=np.uint8))
OUT.mkdir(parents=True, exist_ok=True)
Image.fromarray(canvas).save(OUT / "grid.png")
print("rows: test, then for beta 0.25 and 4: rebuilds, prior samples, mixture samples")
