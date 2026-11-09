"""Keep k pieces: rebuild the picture, and count the numbers."""
import numpy as np
from sklearn.datasets import load_sample_image

photo = load_sample_image("china.jpg").mean(axis=2)
U, S, Vh = np.linalg.svd(photo, full_matrices=False)


def compress(k):
    return (U[:, :k] * S[:k]) @ Vh[:k]


m, n = photo.shape
print(f"{'k':>4}{'numbers kept':>14}{'ratio':>8}{'relative error':>16}")
for k in (1, 5, 20, 50, 100):
    kept = k * (m + n + 1)
    error = np.linalg.norm(photo - compress(k)) / np.linalg.norm(photo)
    print(f"{k:4d}{kept:14d}{m * n / kept:8.1f}{error:16.4f}")
