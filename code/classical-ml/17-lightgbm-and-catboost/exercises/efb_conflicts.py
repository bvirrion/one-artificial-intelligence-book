"""Exercise 5: allowing a few conflicts lets nearly exclusive columns share a bundle."""
import numpy as np
from s07_bundling import greedy_bundles


def main():
    rng = np.random.default_rng(1)
    n, k = 5000, 40
    F = np.eye(k)[rng.integers(0, k, n)]
    noisy = rng.random((n, k)) < 0.002  # generated: a few stray ones, so columns overlap on a few rows
    F = np.maximum(F, noisy)
    return {limit: len(greedy_bundles(F, limit)) for limit in (0, 10, 50, 200)}


if __name__ == "__main__":
    print(main())
