"""The weekend problem: how many tasks a suite needs to tell two task scores apart, by formula and by simulation."""
import math
import random
from statistics import NormalDist

Z = NormalDist().inv_cdf


def n_two_sample(p1, p2, alpha=0.05, power=0.8):
    """Tasks per model for a two-sided test of p1 against p2 (normal approximation, unpooled power term)."""
    bar = (p1 + p2) / 2
    top = Z(1 - alpha / 2) * math.sqrt(2 * bar * (1 - bar)) + Z(power) * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return top**2 / (p1 - p2) ** 2


def rule(p1, p2, f=0.0, g=0.0):
    """The suite-size rule: 16 pbar (1 - pbar) / delta^2, with the grader's errors shrinking delta."""
    o1, o2 = p1 * (1 - g) + (1 - p1) * f, p2 * (1 - g) + (1 - p2) * f
    bar = (o1 + o2) / 2
    return 16 * bar * (1 - bar) / (o1 - o2) ** 2


def rejects(n, p1, p2, rng, alpha=0.05):
    a, b = sum(rng.random() < p1 for _ in range(n)), sum(rng.random() < p2 for _ in range(n))
    bar = (a + b) / (2 * n)
    se = math.sqrt(2 * bar * (1 - bar) / n) or 1.0
    return abs(a - b) / n / se > Z(1 - alpha / 2)


print(f"upper 95% bound after 0 of 300: rule of three {3 / 300:.4f}, exact {1 - 0.05 ** (1 / 300):.4f}")
print(f"tasks for a standard error of 0.01 at p = 0.5: {0.25 / 0.01 ** 2:.0f}")
apart = Z(0.975) ** 2 * (0.02 * 0.98 + 0.05 * 0.95) / 0.03**2
print(f"2% against 5%, 2 standard errors apart only: {apart:.0f} per model")
print(f"2% against 5%, alpha 0.05, power 0.8: {n_two_sample(0.02, 0.05):.0f} per model")
print(f"the suite-size rule: {rule(0.02, 0.05):.0f} per model")
for f in (0.05, 0.12):
    print(f"  with a grader that passes {f:.0%} of wrong replies: {rule(0.02, 0.05, f=f):.0f}")
print(f"  with a grader that fails 20% of right replies: {rule(0.02, 0.05, g=0.2):.0f}")
rng = random.Random(1)
for n in (300, 600, 1200):
    hits = sum(rejects(n, 0.02, 0.05, rng) for _ in range(2000)) / 2000
    print(f"simulated power at n = {n}: {hits:.3f} (2000 trials)")
false = sum(rejects(600, 0.035, 0.035, rng) for _ in range(2000)) / 2000
print(f"simulated false alarm at n = 600, both 3.5%: {false:.3f}")
