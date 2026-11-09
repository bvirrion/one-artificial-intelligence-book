"""Bernoulli and binomial: mean and variance by adding up."""
import numpy as np

rng = np.random.default_rng(6)
p = 0.3
flips = rng.random(1_000_000) < p
print(f"Bernoulli: mean {flips.mean():.4f}  (p = {p})  variance {flips.var():.4f}  (p(1 - p) = {p * (1 - p):.4f})")
n = 20
counts = (rng.random((200_000, n)) < p).sum(axis=1)
print(f"binomial, n = {n}: mean {counts.mean():.4f}  (np = {n * p})")
print(f"variance {counts.var():.4f}  (np(1 - p) = {n * p * (1 - p):.2f})")
print(f"the library's sampler: mean {rng.binomial(n, p, size=200_000).mean():.4f}")
