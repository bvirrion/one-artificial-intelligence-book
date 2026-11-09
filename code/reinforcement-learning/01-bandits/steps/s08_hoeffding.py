import numpy as np

rng = np.random.default_rng(3)
p = 0.5
print("    n     t   frequency   exp(-2 n t^2)")
for n, t in [(10, 0.2), (100, 0.1), (1000, 0.05), (1000, 0.01)]:
    means = rng.binomial(n, p, size=2_000_000) / n
    freq = (means - p >= t).mean()
    print(f"{n:5d} {t:5.2f} {freq:11.4f} {np.exp(-2 * n * t**2):15.4f}")
