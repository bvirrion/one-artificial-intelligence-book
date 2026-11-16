"""Ten samples each: the pixel model of chapter 18 (6,000 steps) and the scaled latent model
at 6,000 and 18,000 steps, all from the same starting-noise seed. Dark is a high value."""
import numpy as np
from _common import OUT
from lab.genzoo import fashion_vae
from PIL import Image
from s02_first_stage import BETA, decode
from s05_scale import SCALE, scaled
from s06_symptom import unit
from s08_fix import fixed

vae = fashion_vae(BETA)
rows = [unit(fixed()[1])[:10]]
rows += [decode(vae, scaled(n, s)[1]["samples"][:10] / SCALE)
         for n, s in (("latent-scaled", 6000), ("latent-scaled-long", 18000))]
SCALE_PX, GAP = 2, 6
tile = 28 * SCALE_PX
canvas = np.full((3 * (tile + GAP) - GAP, 10 * (tile + GAP) - GAP), 255, dtype=np.uint8)
for r, row in enumerate(rows):
    for c, image in enumerate(row):
        pixels = (255 * (1 - image.view(28, 28).clamp(0, 1).double())).round().byte().numpy()
        top, left = r * (tile + GAP), c * (tile + GAP)
        block = np.kron(pixels, np.ones((SCALE_PX, SCALE_PX), np.uint8))
        canvas[top:top + tile, left:left + tile] = block
Image.fromarray(canvas).save(OUT / "samples.png")
print("written")
