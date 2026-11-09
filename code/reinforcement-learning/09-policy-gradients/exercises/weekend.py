"""Weekend problem: one pull of a two-arm softmax, its gradient estimate in closed form, and the best constant."""
import numpy as np

MU0, MU1, S = 1.0, 2.0, 1.0  # arm means and reward noise, as in s01
p = 1 / (1 + np.exp(2.0))  # theta = (2, 0): the better arm's probability, 0.119
mean_g = p * (1 - p) * (MU1 - MU0)


def second_moment(b):
    """E[(R - b)^2 (a - p)^2], with a = 1 for the better arm."""
    return p * (1 - p) ** 2 * ((MU1 - b) ** 2 + S**2) + (1 - p) * p**2 * ((MU0 - b) ** 2 + S**2)


def variance(b):
    return second_moment(b) - mean_g**2


print(f"pulls for a standard deviation equal to E[g]: {variance(0.0) / mean_g**2:.1f}")
b_mean = p * MU1 + (1 - p) * MU0
b_best = (1 - p) * MU1 + p * MU0
print(f"p = {p:.4f}; E[g] = {mean_g:.4f}; E[(a - p)^2] = {p * (1 - p):.4f}")
for name, b in (("no baseline", 0.0), ("mean reward", b_mean), ("best constant", b_best)):
    ratio = variance(b) / variance(b_mean)
    print(f"{name:13s} b = {b:.4f}: variance {variance(b):.4f}, ratio to the mean's {ratio:.4f}")
print(f"gap between the mean and the best: {variance(b_mean) - variance(b_best):.4f}"
      f" = p (1 - p) (2p - 1)^2 (mu1 - mu0)^2 = {p * (1 - p) * (2 * p - 1) ** 2 * (MU1 - MU0) ** 2:.4f}")
print(f"floor that no constant removes, p (1 - p) S^2 = {p * (1 - p) * S**2:.4f}")
print(f"s08's printed trace with the mean, 0.00354, against 2 x variance / 100 = {2 * variance(b_mean) / 100:.5f}")
rng = np.random.default_rng(0)
a = (rng.random(1_000_000) < p).astype(float)
r = rng.normal(np.where(a == 1, MU1, MU0), S)
for name, b in (("no baseline", 0.0), ("mean reward", b_mean), ("best constant", b_best)):
    x = (r - b) * (a - p)
    print(f"simulated, {name:13s}: mean {x.mean():.4f}, variance {x.var():.4f}")
for q in (0.5, 0.9):
    gap = q * (1 - q) * (2 * q - 1) ** 2 * (MU1 - MU0) ** 2
    floor = q * (1 - q) * S**2
    print(f"p = {q}: gap {gap:.4f}, floor {floor:.4f}")
