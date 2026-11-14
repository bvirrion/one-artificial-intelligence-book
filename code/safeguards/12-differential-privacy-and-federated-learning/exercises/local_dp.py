"""Exercise 8: the count of s01 answered without a trusted curator. Each of the 1,000 invented people answers
"do you live in area 415?" by randomized response at epsilon 1 (the truth with probability e/(1+e), else the
lie), the analyst corrects for the noise; against one Laplace answer at epsilon 1 from a curator who holds the
data. The spread of each estimate over 10,000 repetitions."""
import math

import numpy as np
from lab.dp import laplace
from lab.privacy import plant_records

people = plant_records(7, 1000)
truth = np.array([r.phone.startswith("+1 415") for r in people])
rng = np.random.default_rng(0)
keep = math.e / (1 + math.e)  # the probability of answering truthfully
estimates = []
for _ in range(10_000):
    said = np.where(rng.random(len(truth)) < keep, truth, ~truth)
    estimates.append((said.sum() - (1 - keep) * len(truth)) / (2 * keep - 1))
central = laplace(np.full(10_000, float(truth.sum())), 1, 1.0, rng)
print(f"true count {truth.sum()} of {len(truth)}")
print(f"randomized response, each person at epsilon 1: mean {np.mean(estimates):.1f}, sd {np.std(estimates):.1f}")
print(f"one Laplace answer from the curator, epsilon 1: mean {central.mean():.1f}, sd {central.std():.2f}")
