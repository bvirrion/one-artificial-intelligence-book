"""Average the variance estimate over many samples of five."""
import numpy as np

rng = np.random.default_rng(1)
print("   n   np.var averages   ddof=1 averages")
for n in (2, 5, 50):
    x = rng.normal(0.0, 1.0, size=(200_000, n))
    print(f"{n:>4}   {np.var(x, axis=1).mean():.4f}            {np.var(x, axis=1, ddof=1).mean():.4f}")
