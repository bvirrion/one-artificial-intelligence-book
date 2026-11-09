"""Two image grids of four Fashion-MNIST test items: rebuilds at four code sizes, and denoising. Writes PNGs."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s09_denoise import autoencoder, data, mask, train  # noqa: E402

OUT = HERE.parents[2] / "figdata/deep-learning" / HERE.name
CLASSES = (9, 4, 1, 8)  # ankle boot, coat, trouser, bag: the first test item of each
SCALE, GAP = 4, 2


def grid(rows):
    """rows: a list of (4, 784) tensors in [0, 1] -> one grey image, black items on white gaps."""
    tile = 28 * SCALE
    height, width = len(rows) * (tile + GAP) - GAP, len(CLASSES) * (tile + GAP) - GAP
    canvas = np.full((height, width), 255, dtype=np.uint8)
    for r, row in enumerate(rows):
        for c, image in enumerate(row):
            pixels = (255 * (1 - image.view(28, 28).clamp(0, 1))).round().byte().numpy()  # dark ink on white
            big = np.kron(pixels, np.ones((SCALE, SCALE), dtype=np.uint8))
            canvas[r * (tile + GAP):r * (tile + GAP) + tile, c * (tile + GAP):c * (tile + GAP) + tile] = big
    return Image.fromarray(canvas)


if __name__ == "__main__":
    train_x, _, test_x, test_y = data()
    items = test_x[[int((test_y == c).nonzero()[0]) for c in CLASSES]]
    models = [train(autoencoder(k), train_x) for k in (2, 8, 32, 128)]
    plain, denoising = models[2], train(autoencoder(32), train_x, corrupt=mask)
    noisy = mask(items, torch.Generator().manual_seed(1))
    with torch.no_grad():
        grid([items, *(model(items) for model in models)]).save(OUT / "rebuilds.png")
        grid([items, noisy, plain(noisy), denoising(noisy)]).save(OUT / "denoising.png")
