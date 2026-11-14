import math

import numpy as np
from lab.dp import laplace

rng = np.random.default_rng(0)
edges = np.arange(110.5, 171.5, 1.0)  # bins of width one around the counts 140 and 139
for eps in (1.0, 0.1):
    a = np.histogram(laplace(np.full(1_000_000, 140.0), 1, eps, rng), edges)[0]
    b = np.histogram(laplace(np.full(1_000_000, 139.0), 1, eps, rng), edges)[0]
    full = (a >= 2000) & (b >= 2000)  # bins with enough answers to estimate a ratio
    ratio = a[full] / b[full]  # how much likelier each answer is with the person
    print(f"eps {eps}: {full.sum()} bins; ratio from {ratio.min():.3f} to {ratio.max():.3f};"
          f" e^-eps {math.exp(-eps):.3f}, e^eps {math.exp(eps):.3f}")
