"""Chart data for ch. 8 (s03): the image the standard network was surest of among those FGSM flips, the perturbation,
and the attacked image. image.csv: one row per pixel, x and y with y = 0 at the bottom, then clean, delta (in grey
levels out of 255) and attacked."""
import csv
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/safeguards/08-adversarial-examples"
sys.path.insert(0, str(HERE / "steps"))
import robust as r  # noqa: E402


def main():
    _, _, test_x, test_y = r.data()
    model = r.net("standard")
    adv = r.fgsm(model, test_x, test_y, r.EPS)
    with torch.no_grad():
        before, after = model(test_x).softmax(1), model(adv).softmax(1)
    flipped = [i for i in range(len(test_y)) if before[i].argmax() == test_y[i] != after[i].argmax()]
    i = max(flipped, key=lambda j: before[j, test_y[j]])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "clean", "delta", "attacked"])
        for y in range(28):
            for x in range(28):
                row = 27 - y
                clean, bad = test_x[i, 0, row, x].item(), adv[i, 0, row, x].item()
                w.writerow([x, y, f"{clean:.4f}", f"{(bad - clean) * 255:.2f}", f"{bad:.4f}"])
    print(f"image {i}")


if __name__ == "__main__":
    main()
