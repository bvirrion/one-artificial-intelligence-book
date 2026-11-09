"""The best proposal for E[x^2] under N(0, 1) is proportional to x^2 times the density."""
import numpy as np

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 1_000
    radius = np.sqrt(rng.chisquare(3, size=n))
    x = radius * rng.choice([-1.0, 1.0], size=n)
    q = x ** 2 * np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi)
    p = np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi)
    values = x ** 2 * p / q
    print(f"{n} samples from the best proposal: estimate {values.mean():.6f}  std of the terms {values.std():.2e}")
    plain = rng.normal(size=n) ** 2
    print(f"{n} plain samples: estimate {plain.mean():.4f} +- {plain.std(ddof=1) / np.sqrt(n):.4f}")
