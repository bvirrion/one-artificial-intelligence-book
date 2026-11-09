"""Standardised sums of uniforms and of exponentials, against the Gaussian's fractions."""
import numpy as np

rng = np.random.default_rng(4)
rows = 400_000
print("              n   within 1   within 2   above 2")
print("Gaussian          0.6827     0.9545     0.0228")
for name, draw, mean, var in (
    ("uniform", lambda size: rng.random(size), 0.5, 1 / 12),
    ("exponential", lambda size: rng.exponential(1.0, size), 1.0, 1.0),
):
    for n in (1, 2, 5, 30):
        sums = draw((rows, n)).sum(axis=1)
        z = (sums - n * mean) / np.sqrt(n * var)
        one, two, above = (np.abs(z) < 1).mean(), (np.abs(z) < 2).mean(), (z > 2).mean()
        print(f"{name:>11} {n:>3}   {one:.4f}     {two:.4f}     {above:.4f}")
