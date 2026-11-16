"""Five scenes: the original, the hole, and the fill with r = 1, 5 and 10."""
import numpy as np
import torch
from _common import OUT, tile
from PIL import Image
from s01_partial import SCENES
from s06_replace import KNOWN, inpaint

PICK = [0, 1, 2, 3, 4]
holed = SCENES.images[:len(KNOWN)] * KNOWN + 0.5 * (1 - KNOWN)
columns = [SCENES.images[PICK], holed[PICK]] + [inpaint(r)[0][PICK] for r in (1, 5, 10)]
rows = [tile(torch.stack([c[i] for c in columns])) for i in range(len(PICK))]
gap = np.full((4, rows[0].shape[1], 3), 255, np.uint8)
Image.fromarray(np.concatenate(sum(([r, gap] for r in rows), [])[:-1])).save(
    OUT / "inpaint_grid.png")
print("written")
