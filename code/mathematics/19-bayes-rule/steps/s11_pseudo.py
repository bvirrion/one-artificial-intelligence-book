"""Two priors, one weak and one strong, on the same flips of a coin whose bias is 0.7."""
import numpy as np

rng = np.random.default_rng(4)
flips = rng.random(10_000) < 0.7
print("     n   heads   Beta(1, 1)   Beta(50, 50)")
for n in (0, 10, 100, 1_000, 10_000):
    h = int(flips[:n].sum())
    print(f"{n:>6}  {h:>6}   {(1 + h) / (2 + n):>10.4f}   {(50 + h) / (100 + n):>12.4f}")
