"""Exercise 5: a fault that fires with probability p each time the machine runs the canary; k canaries in a run."""
import random

for p, k in ((0.005, 8), (0.005, 400), (0.05, 8)):
    exact = 1 - (1 - p) ** k
    rng = random.Random(5)
    trials = 20000
    caught = sum(any(rng.random() < p for _ in range(k)) for _ in range(trials)) / trials
    print(f"p {p:.3f}  canaries {k:3d}  chance at least one catches it {exact:.3f}  sampled {caught:.3f}")
