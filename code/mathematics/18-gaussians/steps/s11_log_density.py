"""The density of a thousand coordinates, as a number, and as a log."""
import numpy as np

d = 1000
rng = np.random.default_rng(9)
x = rng.normal(size=d)
y = rng.normal(size=d) * 1.1


def phi(v):
    return np.exp(-0.5 * v ** 2) / np.sqrt(2 * np.pi)


print("density at x:", np.prod(phi(x)), " at y:", np.prod(phi(y)))
print("x > y:", bool(np.prod(phi(x)) > np.prod(phi(y))), " y > x:", bool(np.prod(phi(y)) > np.prod(phi(x))))


def log_density(v):
    return -0.5 * v @ v - 0.5 * d * np.log(2 * np.pi)


print(f"log density at x: {log_density(x):.2f}   at y: {log_density(y):.2f}")
print(f"x is more likely than y by a factor of e^{log_density(x) - log_density(y):.1f}")
