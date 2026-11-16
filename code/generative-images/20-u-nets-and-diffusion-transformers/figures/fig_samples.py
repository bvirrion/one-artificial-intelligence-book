"""Ten samples each from the small U-Nets with and without skips (2,000 steps), chapter 18's
U-Net and the DiT (6,000 steps), all from the same starting-noise seed. Dark is high."""
import numpy as np
from _common import OUT
from PIL import Image
from s03_no_skip import tiny
from s06_symptom import unit
from s07_dit import dit
from s08_fix import fixed

models = (lambda: tiny("tiny-skips"), lambda: tiny("tiny-no-skips"), fixed,
          lambda: dit("dit-p4"))
rows = [unit(get()[1])[:10] for get in models]
SCALE_PX, GAP = 2, 6
tile = 28 * SCALE_PX
canvas = np.full((4 * (tile + GAP) - GAP, 10 * (tile + GAP) - GAP), 255, dtype=np.uint8)
for r, row in enumerate(rows):
    for c, image in enumerate(row):
        pixels = (255 * (1 - image.view(28, 28).double())).round().byte().numpy()
        top, left = r * (tile + GAP), c * (tile + GAP)
        canvas[top:top + tile, left:left + tile] = np.kron(pixels, np.ones((2, 2), np.uint8))
Image.fromarray(canvas).save(OUT / "samples.png")
print("written")
