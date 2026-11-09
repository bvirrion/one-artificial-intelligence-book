"""The log-likelihood: the same peak, and no underflow."""
import numpy as np

p = np.linspace(0, 1, 1001)[1:-1]
for heads, n in ((7, 10), (700, 1_000), (7_000, 10_000)):
    likelihood = p ** heads * (1 - p) ** (n - heads)
    log_likelihood = heads * np.log(p) + (n - heads) * np.log(1 - p)
    print(f"n = {n:>6}: largest likelihood {likelihood.max():.3e}   "
          f"peak of the log at p = {p[np.argmax(log_likelihood)]:.3f}   k / n = {heads / n:.3f}")
