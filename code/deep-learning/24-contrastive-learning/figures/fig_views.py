"""One generated texture of each class and two augmented views of it, as one PNG grid."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_views import augment, textures  # noqa: E402

OUT = HERE.parents[2] / "figdata/deep-learning" / HERE.name
SCALE, GAP = 3, 4


def first_of_each_class():
    x, y = textures(200, seed=1)
    return torch.stack([x[(y == c).nonzero()[0, 0]] for c in range(8)])


def grid(rows):
    """rows: a list of (8, 3, 32, 32) tensors in [0, 1] -> one RGB image on white."""
    tile = 32 * SCALE
    height, width = len(rows) * (tile + GAP) - GAP, 8 * (tile + GAP) - GAP
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    for r, row in enumerate(rows):
        for c, image in enumerate(row):
            pixels = (255 * image.permute(1, 2, 0)).round().byte().numpy()
            big = np.kron(pixels, np.ones((SCALE, SCALE, 1), dtype=np.uint8))
            canvas[r * (tile + GAP):r * (tile + GAP) + tile, c * (tile + GAP):c * (tile + GAP) + tile] = big
    return Image.fromarray(canvas)


if __name__ == "__main__":
    x = first_of_each_class()
    g = torch.Generator().manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    grid([x, augment(x, g), augment(x, g)]).save(OUT / "views.png")
