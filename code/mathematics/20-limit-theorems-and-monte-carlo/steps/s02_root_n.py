"""The error of a mean against N: 400 repeats at each size, and the slope on log scales."""
import numpy as np

rng = np.random.default_rng(1)
sizes = np.array([10, 100, 1_000, 10_000, 100_000])
errors = []
for n in sizes:
    heads = rng.binomial(n, 0.5, size=400)
    errors.append(np.sqrt(((heads / n - 0.5) ** 2).mean()))
errors = np.array(errors)
for n, e in zip(sizes, errors, strict=True):
    print(f"N = {n:>6}: root mean square error {e:.5f}   sigma / sqrt(N) = {0.5 / np.sqrt(n):.5f}")
slope = np.polyfit(np.log(sizes), np.log(errors), 1)[0]
print(f"slope on log scales: {slope:.3f}")
