"""The uniform prior's 95% interval after 10 flips, for fixed biases."""
import numpy as np
from scipy.stats import beta

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for bias in (0.02, 0.1, 0.3, 0.5):
        heads = rng.binomial(10, bias, size=200_000)
        low = beta.ppf(0.025, 1 + heads, 11 - heads)
        high = beta.ppf(0.975, 1 + heads, 11 - heads)
        print(f"bias {bias:>4}: covered {((low <= bias) & (bias <= high)).mean():.4f}")
