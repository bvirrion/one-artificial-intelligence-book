"""Exercise 8: a gradient check near a kink. How often does it fail on random points?"""
import numpy as np


def relu(x):
    return np.maximum(0.0, x)


def slope(x):
    return (x > 0).astype(float)


def failure_rate(scale, h, rng, n=1_000_000):
    x = rng.normal(0.0, scale, size=n)
    numeric = (relu(x + h) - relu(x - h)) / (2 * h)
    return float((np.abs(numeric - slope(x)) > 1e-3).mean())


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print(f"{'scale':>7}{'h':>9}{'failing':>11}{'predicted':>11}")
    for scale, h in ((1.0, 1e-5), (1.0, 1e-3), (1e-3, 1e-5), (1e-5, 1e-5)):
        share = 2 * h * np.exp(0) / (np.sqrt(2 * np.pi) * scale)
        print(f"{scale:7.0e}{h:9.0e}{failure_rate(scale, h, rng):11.2e}{share:11.2e}")
