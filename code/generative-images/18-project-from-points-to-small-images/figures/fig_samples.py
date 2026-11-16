"""Ten samples from each image model, all from the same starting noise. High values are
dark ink, as in the book's other image grids."""
import numpy as np
from _common import OUT
from PIL import Image
from s04_images import images
from s06_symptom import unit
from s08_fix import fixed
from s09_flow import flow
from s10_acceptance_run import mutant

rows = [unit(run()[1])[:10] for run in (images, mutant, fixed, flow)]
SCALE, GAP = 2, 6
tile = 28 * SCALE
canvas = np.full((4 * (tile + GAP) - GAP, 10 * (tile + GAP) - GAP), 255, dtype=np.uint8)
for r, row in enumerate(rows):
    for c, image in enumerate(row):
        pixels = (255 * (1 - image.view(28, 28).double())).round().byte().numpy()
        top, left = r * (tile + GAP), c * (tile + GAP)
        canvas[top:top + tile, left:left + tile] = np.kron(pixels, np.ones((SCALE, SCALE), np.uint8))
Image.fromarray(canvas).save(OUT / "samples.png")
print("written")
