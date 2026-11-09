import numpy as np

rng = np.random.default_rng(0)
print("      d      mean       std   1/sqrt(d)")
for d in (2, 10, 100, 1000, 10_000):
    a = rng.normal(size=(2000, d))
    b = rng.normal(size=(2000, d))
    cos = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    print(f"{d:7d} {cos.mean():9.4f} {cos.std():9.4f} {1 / d**0.5:11.4f}")
