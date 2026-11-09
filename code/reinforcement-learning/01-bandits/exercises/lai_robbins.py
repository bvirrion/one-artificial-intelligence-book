"""Exercise 7: the Lai and Robbins slope for these ten Bernoulli arms, against UCB1's bound."""
import math

import numpy as np


def kl(p, q):
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


arms = np.linspace(0.05, 0.95, 10)
best = arms.max()
gaps = best - arms[:-1]
print(f"sum gap / kl(arm, best) = {sum((best - a) / kl(a, best) for a in arms[:-1]):.1f}")
print(f"sum 8 / gap              = {sum(8 / g for g in gaps):.1f}")
print(f"sum 1 / (2 gap) (Pinsker) = {sum(1 / (2 * g) for g in gaps):.1f}")
