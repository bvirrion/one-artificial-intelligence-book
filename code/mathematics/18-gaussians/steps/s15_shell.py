"""A thousand points in a thousand dimensions: where are they?"""
import numpy as np

d = 1000
rng = np.random.default_rng(13)
x = rng.normal(size=(1000, d))
norms = np.linalg.norm(x, axis=1)
print(f"sqrt(d): {np.sqrt(d):.2f}")
print(f"norms: nearest {norms.min():.2f}  mean {norms.mean():.2f}  farthest {norms.max():.2f}  std {norms.std():.3f}")
log_at_origin = -0.5 * d * np.log(2 * np.pi)
print(f"log density at the origin: {log_at_origin:.1f}")
print(f"log density at the nearest point: {log_at_origin - 0.5 * norms.min() ** 2:.1f}")
unit = x / norms[:, None]
cosines = (unit @ unit.T)[np.triu_indices(1000, k=1)]
print(f"cosines, all pairs: mean {cosines.mean():.4f}  std {cosines.std():.4f}  largest {np.abs(cosines).max():.3f}")
print(f"1/sqrt(d): {1 / np.sqrt(d):.4f}")
print(f"size in memory of the table: {x.nbytes / 1e6:.0f} MB")
