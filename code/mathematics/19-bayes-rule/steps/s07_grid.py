"""A prior over a coin's bias on a grid: multiply by the likelihood, and normalise."""
import numpy as np

p = np.linspace(0, 1, 101)
prior = np.ones_like(p) / p.size
heads, tails = 7, 3
likelihood = p ** heads * (1 - p) ** tails
posterior = prior * likelihood
posterior /= posterior.sum()
print(f"posterior mode: {p[posterior.argmax()]:.2f}")
print(f"posterior mean: {(p * posterior).sum():.4f}")
print(f"P(bias > 0.5 | data): {posterior[p > 0.5].sum():.4f}")
