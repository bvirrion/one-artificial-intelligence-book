"""Eight generated textures, the 25 % of patches the MAE sees, and its rebuild, as one PNG grid."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s08_mae import textures, trained_mae  # noqa: E402

OUT = HERE.parents[2] / "figdata/deep-learning" / HERE.name
SCALE, GAP = 3, 4


def unpatch(tokens):
    """(n, 64, 48) patches back to (n, 3, 32, 32) images."""
    x = tokens.reshape(len(tokens), 8, 8, 3, 4, 4).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(len(tokens), 3, 32, 32)


def grid(rows):
    tile = 32 * SCALE
    canvas = np.full((len(rows) * (tile + GAP) - GAP, 8 * (tile + GAP) - GAP, 3), 255, np.uint8)
    for r, row in enumerate(rows):
        for c, image in enumerate(row):
            pixels = (255 * image.clamp(0, 1).permute(1, 2, 0)).round().byte().numpy()
            top, left = r * (tile + GAP), c * (tile + GAP)
            canvas[top:top + tile, left:left + tile] = np.kron(pixels, np.ones((SCALE, SCALE, 1), np.uint8))
    return Image.fromarray(canvas)


if __name__ == "__main__":
    x, y = textures(200, seed=1)
    x = torch.stack([x[(y == c).nonzero()[0, 0]] for c in range(8)])
    model, _ = trained_mae()
    with torch.no_grad():
        rebuilt, tokens, hidden = model.rebuild(x, 0.75, torch.Generator().manual_seed(1))
    seen = tokens.masked_fill(hidden[..., None], 0.5)
    pasted = torch.where(hidden[..., None], rebuilt, tokens)
    OUT.mkdir(parents=True, exist_ok=True)
    grid([x, unpatch(seen), unpatch(pasted)]).save(OUT / "mae.png")
