"""Predict the error before computing it: the Eckart-Young tail."""
import numpy as np
from sklearn.datasets import load_sample_image

photo = load_sample_image("china.jpg").mean(axis=2)
U, S, Vh = np.linalg.svd(photo, full_matrices=False)


def compress(k):
    return (U[:, :k] * S[:k]) @ Vh[:k]


m, n = photo.shape
total = np.linalg.norm(photo)
print(f"{'k':>4}{'ratio':>8}{'measured':>12}{'predicted':>12}{'gap':>11}")
for k in (1, 5, 20, 50, 100, 200, 400):
    measured = np.linalg.norm(photo - compress(k)) / total
    predicted = np.sqrt((S[k:] ** 2).sum()) / total
    print(f"{k:4d}{m * n / (k * (m + n + 1)):8.1f}{measured:12.6f}{predicted:12.6f}{abs(measured - predicted):11.1e}")
