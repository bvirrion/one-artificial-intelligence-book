"""One dot product per row of the batch."""
import numpy as np

rng = np.random.default_rng(1)
a = rng.normal(size=(1000, 8))
b = rng.normal(size=(1000, 8))

by_einsum = np.einsum("bi,bi->b", a, b)
by_sum = (a * b).sum(axis=1)
by_loop = np.array([a[n] @ b[n] for n in range(1000)])
print("shape:", by_einsum.shape)
print("largest gap to (a * b).sum(1):", np.abs(by_einsum - by_sum).max())
print("largest gap to the loop:      ", np.abs(by_einsum - by_loop).max())
print("a @ b.T has shape:", (a @ b.T).shape, " the diagonal is what we wanted")
