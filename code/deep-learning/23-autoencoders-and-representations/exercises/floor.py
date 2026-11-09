"""Exercise 2 and the weekend problem: the singular values of the training images, and the PCA floor."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_autoencoder import data  # noqa: E402
from s04_pca import pca  # noqa: E402

train_x, _, _, _ = data()
_, s, _ = pca(train_x)
energy = s**2 / train_x.numel()  # each direction's share of the squared error per pixel
total = energy.sum()
print(f"total: {total:.5f} per pixel (the error of the mean image on the training set)")
print("   k   sigma_k^2 per pixel   floor (sum after k)   share of the total kept")
for k in (1, 2, 4, 8, 16, 32, 64, 128, 256):
    print(f" {k:3d}   {energy[k - 1]:19.6f}   {energy[k:].sum():19.5f}   {1 - energy[k:].sum() / total:23.3f}")
