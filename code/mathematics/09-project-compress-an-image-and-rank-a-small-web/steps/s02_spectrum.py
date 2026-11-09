"""A photograph as a matrix."""
import time

import numpy as np
from sklearn.datasets import load_sample_image

photo = load_sample_image("china.jpg").mean(axis=2)
print("shape:", photo.shape, " numbers:", photo.size)
print("range:", photo.min(), "to", photo.max(), " type:", photo.dtype)
print("top-left corner:\n", photo[:3, :4].round(1))

start = time.perf_counter()
U, S, Vh = np.linalg.svd(photo, full_matrices=False)
print(f"svd on the laptop: {time.perf_counter() - start:.3f} s")
print("largest singular values:", S[:5].round(0))
print("smallest:", S[-2:].round(2))
print("share of squares in the first:", (S[0] ** 2 / (S ** 2).sum()).round(4))
