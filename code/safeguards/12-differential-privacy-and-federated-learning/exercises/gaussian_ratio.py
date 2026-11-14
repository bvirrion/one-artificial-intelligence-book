"""Exercise 2: s02's histogram ratio with Gaussian noise instead of Laplace noise, at the noise multiplier that
makes one answer (1, 1e-5)-differentially private. The ratio in each bin, and where it passes e^1."""
import math

import numpy as np
from lab.dp import gaussian

SIGMA = math.sqrt(2 * math.log(1.25 / 1e-5)) / 1.0  # one Gaussian answer at (1, 1e-5)
rng = np.random.default_rng(0)
edges = np.arange(119.5, 161.5, 2.0)
a = np.histogram(gaussian(np.full(4_000_000, 140.0), 1, SIGMA, rng), edges)[0]
b = np.histogram(gaussian(np.full(4_000_000, 139.0), 1, SIGMA, rng), edges)[0]
print(f"noise multiplier {SIGMA:.3f}; e^1 = {math.e:.3f}")
for k in range(len(a)):
    exact = math.exp(((edges[k] + 1 - 139) ** 2 - (edges[k] + 1 - 140) ** 2) / (2 * SIGMA ** 2))
    print(f"answers {edges[k] + 0.5:.0f}-{edges[k + 1] - 0.5:.0f}: counts {a[k]:>7} and {b[k]:>7},"
          f" ratio {a[k] / max(b[k], 1):.3f}; the densities' ratio at the bin's centre {exact:.3f}")
# the densities' ratio is exp((2x - 279) / (2 sigma^2)); it passes e^1 at x = 139.5 + sigma^2
far = 139.5 + SIGMA ** 2
tail = 0.5 * math.erfc((far - 140) / (SIGMA * math.sqrt(2)))
print(f"the ratio passes e^1 above {far:.1f}; with the person in, an answer lands there with probability {tail:.2e}")
