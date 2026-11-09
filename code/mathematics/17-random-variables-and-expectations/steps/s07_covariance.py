"""Variances add for independent variables. Covariance is the term that goes missing otherwise."""
import numpy as np

rng = np.random.default_rng(5)
n = 1_000_000
x = rng.normal(size=n)
z = rng.normal(size=n)
y = 0.8 * x + 0.6 * rng.normal(size=n)
print(f"independent: Var(x + z) {(x + z).var():.4f}   Var x + Var z {x.var() + z.var():.4f}")
print(f"dependent:   Var(x + y) {(x + y).var():.4f}   Var x + Var y {x.var() + y.var():.4f}")
cov = ((x - x.mean()) * (y - y.mean())).mean()
print(f"Cov(x, y) {cov:.4f}   Var x + Var y + 2 Cov {x.var() + y.var() + 2 * cov:.4f}")

d = 100
a = rng.normal(size=(100_000, d))
b = rng.normal(size=(100_000, d))
dots = (a * b).sum(axis=1)
print(f"a dot product of {d} independent terms: mean {dots.mean():.3f}, variance {dots.var():.1f}")
