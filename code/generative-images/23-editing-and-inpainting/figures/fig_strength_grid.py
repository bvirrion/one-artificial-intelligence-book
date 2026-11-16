"""Four scenes, their exact recolouring, and SDEdit at strengths 0.2, 0.4, 0.6, 0.8 and 1."""
import numpy as np
import torch
from _common import OUT, tile
from PIL import Image
from s01_partial import SCENES, regenerate
from s02_sdedit import recolour

PICK = [0, 1, 2, 3]
captions, target = recolour(SCENES)
columns = [SCENES.images[PICK], target[PICK]]
columns += [regenerate(SCENES.images, captions, k)[PICK] for k in (20, 40, 60, 80, 100)]
rows = [tile(torch.stack([c[i] for c in columns])) for i in range(len(PICK))]
gap = np.full((4, rows[0].shape[1], 3), 255, np.uint8)
Image.fromarray(np.concatenate(sum(([r, gap] for r in rows), [])[:-1])).save(
    OUT / "strength_grid.png")
for i in PICK:
    print(SCENES.captions[i], "->", captions[i])
