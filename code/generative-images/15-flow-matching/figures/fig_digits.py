"""Ten noises on the digits sampled by the flow with Euler at 2, 5, 10, 20 and 100 calls.
Ink is dark."""
import numpy as np
import torch
from _common import OUT
from PIL import Image
from s07_sample import sample
from s11_images import digit_models

model, _ = digit_models()
noise = torch.randn(10, 64, generator=torch.Generator().manual_seed(5))
rows = [sample(model, noise, c) for c in (2, 5, 10, 20, 100)]
SCALE, GAP = 6, 4
tile = 8 * SCALE
canvas = np.full((5 * (tile + GAP) - GAP, 10 * (tile + GAP) - GAP), 255, dtype=np.uint8)
for r, row in enumerate(rows):
    for c, image in enumerate(row):
        pixels = (255 * (1 - (image.view(8, 8) + 1) / 2).clamp(0, 1)).round().byte().numpy()
        top, left = r * (tile + GAP), c * (tile + GAP)
        block = np.kron(pixels, np.ones((SCALE, SCALE), np.uint8))
        canvas[top:top + tile, left:left + tile] = block
Image.fromarray(canvas).save(OUT / "digits.png")
print("written")
