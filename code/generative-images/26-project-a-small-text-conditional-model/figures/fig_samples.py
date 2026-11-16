"""Eight validation captions: four samples each (seeds 0-3), scale 3, 25 DDIM steps."""
import numpy as np
import torch
from _common import OUT, tile
from PIL import Image
from s02_data import VAL
from s06_guidance import samples

PICK = list(range(8))
seeds = [samples(3.0, 25, seed=s) for s in range(4)]
rows = [tile(torch.stack([VAL.images[i]] + [x[i] for x in seeds])) for i in PICK]
gap = np.full((4, rows[0].shape[1], 3), 255, np.uint8)
Image.fromarray(np.concatenate(sum(([r, gap] for r in rows), [])[:-1])).save(
    OUT / "samples.png")
with open(OUT / "captions.txt", "w", encoding="utf8") as f:
    f.writelines(VAL.captions[i] + "\n" for i in PICK)
print("written")
