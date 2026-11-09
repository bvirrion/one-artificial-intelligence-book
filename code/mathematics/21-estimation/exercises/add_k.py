"""Exercise 5: choose the pseudo-count k by held-out log-likelihood."""
import numpy as np

true = np.array([0.30, 0.25, 0.20, 0.15, 0.08, 0.02])
rng = np.random.default_rng(25)
print("    k   mean held-out log-likelihood per roll")
results = {}
for k in (0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0):
    scores = []
    for _ in range(2_000):
        counts = np.bincount(rng.choice(6, size=30, p=true), minlength=6)
        estimate = (counts + k) / (30 + 6 * k)
        scores.append((true * np.log(estimate)).sum())
    results[k] = np.mean(scores)
    print(f"{k:>5}   {results[k]:.4f}")
print(f"with the true probabilities: {(true * np.log(true)).sum():.4f}")
