"""Weights p/q have mean 1 under q. Their sample mean is a cheap diagnostic."""
import math

import numpy as np

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("proposal scale   mean weight   largest weight   share of the weight in the largest")
    for scale in (2.0, 1.0, 0.7, 0.5, 0.3):
        x = rng.normal(0.0, scale, size=100_000)
        w = np.exp(-0.5 * x ** 2 + 0.5 * (x / scale) ** 2) * scale
        print(f"{scale:>14}   {w.mean():>11.4f}   {w.max():>14.3g}   {w.max() / w.sum():>10.4f}")
    print(f"the weights' variance is finite only for scales above 1 / sqrt(2) = {1 / math.sqrt(2):.4f}")
