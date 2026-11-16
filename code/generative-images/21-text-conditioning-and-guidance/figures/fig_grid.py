"""Eight samples of one caption at scales 0, 1, 3 and 10, then 3 and 10 with thresholding."""
import numpy as np
from _common import OUT
from PIL import Image
from s06_cfg import SPREAD, raw_samples
from s07_threshold import Thresholded

ROWS = ((0.0, None), (1.0, None), (3.0, None), (10.0, None), (3.0, Thresholded),
        (10.0, Thresholded))
SCALE_PX, GAP = 2, 4
tile = 32 * SCALE_PX
canvas = np.full((len(ROWS) * (tile + GAP) - GAP, 8 * (tile + GAP) - GAP, 3), 255, np.uint8)
for r, (scale, wrap) in enumerate(ROWS):
    for c in range(8):
        x = raw_samples(SPREAD, scale, seed=c + 1, wrap=wrap)[0]
        pixels = (255 * ((x + 1) / 2).clamp(0, 1)).round().byte().permute(1, 2, 0).numpy()
        top, left = r * (tile + GAP), c * (tile + GAP)
        big = np.kron(pixels, np.ones((SCALE_PX, SCALE_PX, 1), np.uint8))
        canvas[top:top + tile, left:left + tile] = big
Image.fromarray(canvas).save(OUT / "grid.png")
print("caption:", SPREAD[0])
