"""Box--Muller: two uniforms make two independent standard normals."""
import numpy as np

rng = np.random.default_rng(3)
u1 = rng.random(1_000_000)
u2 = rng.random(1_000_000)
r = np.sqrt(-2 * np.log(1 - u1))
theta = 2 * np.pi * u2
a = r * np.cos(theta)
b = r * np.sin(theta)
print(f"a: mean {a.mean():.4f}  variance {a.var():.4f}")
print(f"b: mean {b.mean():.4f}  variance {b.var():.4f}")
print(f"E[ab]: {(a * b).mean():.4f}")
print(f"within 1 of 0: {(np.abs(a) < 1).mean():.4f}  within 2: {(np.abs(a) < 2).mean():.4f}")
print(f"mean of a^2 + b^2: {(a ** 2 + b ** 2).mean():.4f}")
