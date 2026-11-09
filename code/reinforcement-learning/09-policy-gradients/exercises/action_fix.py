"""Exercise 7: an action-dependent baseline, and the term that removes its bias."""
import numpy as np
from common import MEANS, exact_gradient, policy

rng, theta = np.random.default_rng(0), np.array([2.0, 0.0])
pi = policy(theta)
b = MEANS.copy()  # b(a), the pulled arm's mean
correction = (b[:, None] * (np.diag(pi) - np.outer(pi, pi))).sum(axis=0)  # the sum over a of b(a) grad pi(a)
rows = {"biased": [], "corrected": []}
for _ in range(1000):
    a = rng.choice(2, size=100, p=pi)
    r = rng.normal(MEANS[a], 1.0)
    g = ((r - b[a])[:, None] * (np.eye(2)[a] - pi)).mean(axis=0)
    rows["biased"].append(g)
    rows["corrected"].append(g + correction)
print(f"exact {exact_gradient(theta).round(4)}; correction {correction.round(4)}")
for name, g in rows.items():
    g = np.array(g)
    print(f"{name:9s} mean {g.mean(axis=0).round(4)}, variance {g.var(axis=0).sum():.5f}")
