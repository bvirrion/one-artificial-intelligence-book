"""Independent Gaussians add to a Gaussian. Standardising sends any one of them to the standard one."""
import numpy as np

rng = np.random.default_rng(2)
x = rng.normal(1.0, 2.0, size=1_000_000)
y = rng.normal(3.0, 1.5, size=1_000_000)
total = x + y
print(f"mean {total.mean():.4f}  (1 + 3)   variance {total.var():.4f}  (2^2 + 1.5^2 = {2 ** 2 + 1.5 ** 2})")
z = (total - 4.0) / 2.5
print(f"standardised: mean {z.mean():.4f}  variance {z.var():.4f}")
for k in (1, 2, 3):
    print(f"within {k}: {(np.abs(z) < k).mean():.4f}")
