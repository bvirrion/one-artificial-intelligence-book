"""The default asks for all of U. On a tall matrix, that is most of the memory."""
import time

import numpy as np

rng = np.random.default_rng(0)
A = rng.normal(size=(5000, 20))
print(f"A: {A.nbytes / 1e6:.1f} MB")

start = time.perf_counter()
U, S, Vh = np.linalg.svd(A, full_matrices=False)
thin = time.perf_counter() - start
print(f"thin U {U.shape}: {U.nbytes / 1e6:.1f} MB")

start = time.perf_counter()
U, S, Vh = np.linalg.svd(A)
full = time.perf_counter() - start
print(f"full U {U.shape}: {U.nbytes / 1e6:.1f} MB")
print(f"laptop: thin {thin:.3f} s, full {full:.3f} s")
