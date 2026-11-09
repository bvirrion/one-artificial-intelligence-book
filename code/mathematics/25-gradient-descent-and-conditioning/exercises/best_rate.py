"""Exercise: the rate that makes the slowest multiplier smallest."""
import numpy as np

mu, big = 1.0, 10.0
rates = np.linspace(0.001, 0.2, 2_000)
slowest = np.maximum(np.abs(1 - rates * mu), np.abs(1 - rates * big))
best = rates[slowest.argmin()]
print(f"best rate on the grid {best:.4f}   2/(mu + L) = {2 / (mu + big):.4f}")
print(f"slowest multiplier there {slowest.min():.4f}   (k - 1)/(k + 1) = {(big - mu) / (big + mu):.4f}")
print(f"at 1/L: {max(abs(1 - mu / big), abs(1 - 1)):.4f}")
