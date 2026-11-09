"""Exercise 3: the best loss a bag can reach on the copy task, by simulation.

A model without position knows the current token and the multiset of tokens before it. The target, three places
back, is one of those tokens, and nothing tells which, so the best bet is each token's share of the multiset."""
import math
import random

random.seed(0)
total, n = 0.0, 0
for _ in range(20_000):
    x = [random.randrange(16) for _ in range(32)]
    for t in range(3, 32):
        before = x[:t]
        total -= math.log(before.count(x[t - 3]) / t)
        n += 1
print(f"best loss of a bag: {total / n:.3f} over {n} predictions")
print(f"chance: {math.log(16):.3f}")
