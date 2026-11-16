"""Ten digits from the masked model at 4, 16 and 64 unmasking steps, and ten from the
uniform-noise model in its 16 steps. Ink is dark."""
import numpy as np
import torch
from _common import OUT
from PIL import Image
from s03_digits import digits_model, sample
from s05_uniform import K, T, reverse, uniform_model

model, _ = digits_model()
rows = [sample(model, 10, s, torch.Generator().manual_seed(9)) for s in (4, 16, 64)]
uniform, g = uniform_model()[0], torch.Generator().manual_seed(9)
x = torch.randint(K, (10, 64), generator=g)
with torch.no_grad():
    for t in range(T, 0, -1):
        p = reverse(uniform, x, torch.full((10,), t))
        x = torch.multinomial(p.flatten(0, 1), 1, generator=g).view(x.shape)
rows.append(x)
SCALE, GAP = 6, 4
tile = 8 * SCALE
canvas = np.full((4 * (tile + GAP) - GAP, 10 * (tile + GAP) - GAP), 255, dtype=np.uint8)
for r, row in enumerate(rows):
    for c, image in enumerate(row):
        pixels = (255 * (1 - image.view(8, 8).double() / 16)).round().byte().numpy()
        top, left = r * (tile + GAP), c * (tile + GAP)
        block = np.kron(pixels, np.ones((SCALE, SCALE), np.uint8))
        canvas[top:top + tile, left:left + tile] = block
Image.fromarray(canvas).save(OUT / "digits.png")
print("written")
