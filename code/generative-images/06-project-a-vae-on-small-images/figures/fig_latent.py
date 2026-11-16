"""Encoder means of 2,000 test images and 500 prior draws, on the means' two principal directions."""
import csv
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.genzoo import fashion_vae  # noqa: E402
from s05_latent_map import means_and_labels, pca  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
means, labels = means_and_labels(fashion_vae(beta=1.0))
centre, axes, _ = pca(means)
prior = torch.randn(500, 196, generator=torch.Generator().manual_seed(2))
with open(OUT / "latent_means.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x", "y", "label"])
    flat = ((means[:2000] - centre) @ axes.T).tolist()
    for (a, b), c in zip(flat, labels[:2000].tolist(), strict=True):
        w.writerow([f"{a:.3f}", f"{b:.3f}", c])
with open(OUT / "latent_prior.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x", "y"])
    for a, b in ((prior - centre) @ axes.T).tolist():
        w.writerow([f"{a:.3f}", f"{b:.3f}"])
names = ("T-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "boot")
flat = (means - centre) @ axes.T
with open(OUT / "latent_centres.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x", "y", "name"])
    placed = []
    for c, name in enumerate(names):
        a, b = flat[labels == c].median(0).values.tolist()
        while any(abs(a - p) < 2.2 and abs(b - q) < 0.6 for p, q in placed):
            b -= 0.7  # move a label down until it clears the ones already placed
        placed.append((a, b))
        w.writerow([f"{a:.3f}", f"{b:.3f}", name])
print("means spread", ((means - centre) @ axes.T).std(0).tolist())
