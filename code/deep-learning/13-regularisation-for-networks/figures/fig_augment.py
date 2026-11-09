"""Write the augmentation grid: four generated shapes, then three shifts and a mirror of each, as one mosaic."""
import csv
from pathlib import Path

import torch
from lab.images import make_shapes
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name
SIZE, GAP = 16, 2


def shift(images, most=2):
    n, _, h, w = images.shape
    padded = F.pad(images, (most, most, most, most))
    dy, dx = torch.randint(0, 2 * most + 1, (2, n))
    return torch.stack([padded[i, :, dy[i]:dy[i] + h, dx[i]:dx[i] + w] for i in range(n)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    images, _ = make_shapes(4, seed=14)
    torch.manual_seed(0)
    columns = [images, shift(images), shift(images), shift(images), images.flip(3)]
    step = SIZE + GAP
    mosaic = torch.zeros(4 * step - GAP, len(columns) * step - GAP)
    for c, column in enumerate(columns):
        for r in range(4):
            mosaic[r * step:r * step + SIZE, c * step:c * step + SIZE] = column[r, 0]
    with (OUT / "augment.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["x", "y", "v"])
        for r in range(mosaic.shape[0]):
            for c in range(mosaic.shape[1]):
                out.writerow([c, r, f"{mosaic[r, c].item():.2f}"])


if __name__ == "__main__":
    main()
