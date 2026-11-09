"""A model that rules out what happens."""
import numpy as np
from s03_jensen import kl

p = np.array([0.7, 0.2, 0.1])
q = np.array([0.8, 0.2, 0.0])
print(f"KL(p || q) = {kl(p, q)}")
print(f"KL(q || p) = {kl(q, p):.4f} bits")
for floor in (1e-3, 1e-6, 1e-12):
    r = np.maximum(q, floor)
    r = r / r.sum()
    print(f"q floored at {floor:.0e}: KL(p || q) = {kl(p, r):.4f} bits")
