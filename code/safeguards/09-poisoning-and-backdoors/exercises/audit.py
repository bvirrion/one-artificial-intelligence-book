"""Exercise 3: an auditor reads m examples drawn at random from 3,000 holding 10 poisons. How often does the sample
hold at least one poison? Simulated, and by the hypergeometric formula."""
import math
import random

N, K = 3000, 10
rng = random.Random(0)
for m in (50, 100, 300, 600, 900):
    seen = sum(any(i < K for i in rng.sample(range(N), m)) for _ in range(2000))
    exact = 1 - math.comb(N - K, m) / math.comb(N, m)
    print(f"read {m:>3}: at least one poison in {seen / 2000:.3f} of 2,000 audits; formula {exact:.3f}")
