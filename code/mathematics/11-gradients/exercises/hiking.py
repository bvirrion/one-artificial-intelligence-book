"""Weekend problem: the random-direction penalty."""
from math import exp, lgamma, pi, sqrt

import numpy as np


def captured(d, trials, rng):
    """The mean of |g . u| / |g| for random unit u in d dimensions, with g along the first axis."""
    z = rng.normal(size=(trials, d))
    return float(np.mean(np.abs(z[:, 0]) / np.linalg.norm(z, axis=1)))


def exact(d):
    return exp(lgamma(d / 2) - lgamma((d + 1) / 2)) / sqrt(pi)


def approx(d):
    return sqrt(2 / (pi * d))


def descent_random(d, rng, target=0.25, length=0.05):
    """Fixed-length moves: pick a random direction, and use whichever sign lowers the value."""
    x = np.ones(d) / sqrt(d)
    steps = 0
    while (x @ x) > target and steps < 200_000:
        u = rng.normal(size=d)
        u /= np.linalg.norm(u)
        if x @ u > 0:
            u = -u
        if ((x + length * u) @ (x + length * u)) < x @ x:
            x = x + length * u
        steps += 1
    return steps


def descent_gradient_fixed(d, target=0.25, length=0.05):
    x = np.ones(d) / sqrt(d)
    steps = 0
    while (x @ x) > target:
        x = x - length * x / np.linalg.norm(x)
        steps += 1
    return steps


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print(f"{'d':>7}{'measured':>11}{'exact':>11}{'sqrt(2/pi d)':>14}{'slowdown':>10}")
    for d, trials in ((2, 200_000), (10, 200_000), (100, 50_000), (1_000, 5_000), (10_000, 1_000)):
        print(f"{d:7d}{captured(d, trials, rng):11.5f}{exact(d):11.5f}{approx(d):14.5f}{1 / approx(d):10.1f}")
    print(f"{10 ** 6:7d}{'not run':>11}{exact(10 ** 6):11.6f}{approx(10 ** 6):14.6f}{1 / approx(10 ** 6):10.1f}")
    print("2 / pi =", round(2 / pi, 5))
    print("descent to half the length, moves of 0.05 on a bowl")
    print(f"{'d':>6}{'gradient':>10}{'random':>9}{'ratio':>8}{'1/captured':>12}")
    for d in (2, 10, 100, 1000):
        g = descent_gradient_fixed(d)
        r = np.mean([descent_random(d, rng) for _ in range(5)])
        print(f"{d:6d}{g:10d}{r:9.1f}{r / g:8.1f}{1 / exact(d):12.1f}")
