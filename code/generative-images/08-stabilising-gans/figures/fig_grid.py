"""Rows: the style generator at psi = 1, 0.7, 0.5, 0.25, 0; then two codes A and B and their mixes
(A, B, B) and (A, A, B) over the three layers; ten images each."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s10_style import Z, trained  # noqa: E402
from s11_truncation import truncated  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
SCALE, GAP, COLS = 3, 3, 10
G, w_avg, _ = trained()
z = torch.randn(500, Z, generator=torch.Generator().manual_seed(4))[:COLS]
g = torch.Generator().manual_seed(6)
with torch.no_grad():
    rows = [truncated(G, w_avg, z, psi) for psi in (1.0, 0.7, 0.5, 0.25, 0.0)]
    wa, wb = (G.mapping(torch.randn(500, Z, generator=g))[:COLS] for _ in range(2))
    rows += [G.synthesise(ws) for ws in ([wa] * 3, [wb] * 3, [wa, wb, wb], [wa, wa, wb])]
tile = 28 * SCALE
canvas = np.full((len(rows) * (tile + GAP) - GAP, COLS * (tile + GAP) - GAP), 255, dtype=np.uint8)
for r, row in enumerate(rows):
    for c, image in enumerate(row):
        pixels = (255 * (1 - image.view(28, 28).clamp(0, 1))).round().byte().numpy()
        y, x0 = r * (tile + GAP), c * (tile + GAP)
        canvas[y:y + tile, x0:x0 + tile] = np.kron(pixels, np.ones((SCALE, SCALE), dtype=np.uint8))
OUT.mkdir(parents=True, exist_ok=True)
Image.fromarray(canvas).save(OUT / "grid.png")
print("rows: psi 1, 0.7, 0.5, 0.25, 0; A; B; (A, B, B); (A, A, B)")
