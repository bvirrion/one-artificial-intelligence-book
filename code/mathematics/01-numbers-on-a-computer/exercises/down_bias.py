"""Why the float32 sum of 1/k, smallest terms first, is off by far more than random rounding would give."""
import numpy as np


def measure(n=10_000_000):
    k32 = np.arange(1, n + 1, dtype=np.float32)
    k64 = np.arange(1.0, n + 1.0)
    error = np.cumsum((1 / k32)[::-1]).astype(np.float64) - np.cumsum((1 / k64)[::-1])
    per_add = np.diff(error)
    return error[-1], per_add.mean(), per_add.std(), per_add.std() * n**0.5


if __name__ == "__main__":
    total, mean, std, random_walk = measure()
    print(f"total error {total:.6f}")
    print(f"mean per addition {mean:.3g}, std per addition {std:.3g}")
    print(f"size if the signs were random: {random_walk:.6f}, ratio {abs(total) / random_walk:.0f}")
