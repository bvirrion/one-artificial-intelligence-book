"""Write the picture chart: one channel of a generated image, moved to NCHW by permute and by reshape."""
import csv
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name
SIZE = 16


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    image = torch.zeros(1, SIZE, SIZE, 3)
    image[0, 2:6, 2:14, 0] = 1.0
    image[0, 6:14, 6:10, 0] = 1.0
    image[0, 2:6, 2:14, 1] = 0.6
    image[0, :, :, 2] = 0.3
    right = image.permute(0, 3, 1, 2)[0, 0]
    wrong = image.reshape(1, 3, SIZE, SIZE)[0, 0]
    for name, picture in (("picture_right", right), ("picture_wrong", wrong)):
        with (OUT / f"{name}.csv").open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["x", "y", "v"])
            for r in range(SIZE):
                for c in range(SIZE):
                    out.writerow([c, r, f"{picture[r, c].item():.2f}"])


if __name__ == "__main__":
    main()
