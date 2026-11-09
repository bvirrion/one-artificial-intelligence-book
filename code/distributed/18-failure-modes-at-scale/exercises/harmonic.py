"""Exercise 2: the mean of the largest of n exponential delays with mean m is m times the n-th harmonic number."""
import numpy as np

rng = np.random.default_rng(1)
for n in (1, 10, 100, 1000, 10000):
    exact = 0.05 * sum(1 / k for k in range(1, n + 1))
    trials = 2000 if n < 10000 else 300
    sampled = np.mean([rng.exponential(0.05, n).max() for _ in range(trials)])
    approx = 0.05 * (np.log(n) + 0.5772)
    print(f"n {n:5d}  0.05 H_n {exact:.4f}  sampled {sampled:.4f}  0.05 (ln n + 0.5772) {approx:.4f}")
