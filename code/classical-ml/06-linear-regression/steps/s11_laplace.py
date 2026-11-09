import numpy as np

rng = np.random.default_rng(1)
print("sample of 25, 20000 repeats: spread of two estimates of the centre")
for name, draw in (("Gaussian", rng.standard_normal), ("Laplace", lambda s: rng.laplace(0, 2**-0.5, s))):
    sample = draw((20000, 25))
    mean, median = sample.mean(axis=1), np.median(sample, axis=1)
    print(f"{name:9s} mean {mean.std():.4f}  median {median.std():.4f}")
