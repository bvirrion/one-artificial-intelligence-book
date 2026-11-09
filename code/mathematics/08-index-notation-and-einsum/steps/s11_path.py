"""Three matrices, two orders, and the plan from einsum_path."""
import time

import numpy as np

rng = np.random.default_rng(4)
A = rng.normal(size=(10, 100))
B = rng.normal(size=(100, 5))
C = rng.normal(size=(5, 50))

path, report = np.einsum_path("ij,jk,kl->il", A, B, C, optimize="greedy")
print(path)
print(report)
print("(A B) C multiplies:", 10 * 100 * 5 + 10 * 5 * 50)
print("A (B C) multiplies:", 100 * 5 * 50 + 10 * 100 * 50)
print("all four letters at once:", 10 * 100 * 5 * 50)

A, B, C = rng.normal(size=(40, 300)), rng.normal(size=(300, 20)), rng.normal(size=(20, 200))
for optimize in (False, True):
    start = time.perf_counter()
    out = np.einsum("ij,jk,kl->il", A, B, C, optimize=optimize)
    print(f"optimize={optimize!s:5}: {time.perf_counter() - start:.4f} s on the laptop, shape {out.shape}")
