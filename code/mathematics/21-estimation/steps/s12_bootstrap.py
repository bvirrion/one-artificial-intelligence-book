"""The bootstrap: the standard error of a median from one sample."""
import numpy as np

rng = np.random.default_rng(12)
x = rng.exponential(1.0, size=51)
idx = rng.integers(0, x.size, size=(5_000, x.size))
medians = np.median(x[idx], axis=1)
print(f"median of the sample: {np.median(x):.4f}")
print(f"bootstrap standard error: {medians.std():.4f}")
repeats = np.median(rng.exponential(1.0, size=(100_000, 51)), axis=1)
print(f"spread over 100000 new samples: {repeats.std():.4f}")
