"""P(Z > 4) by plain sampling."""
import math

import numpy as np

truth = 0.5 * math.erfc(4 / math.sqrt(2))
print(f"the truth: {truth:.3e}")
rng = np.random.default_rng(8)
for n in (10_000, 100_000, 1_000_000):
    hits = rng.normal(size=n) > 4
    se = hits.std(ddof=1) / math.sqrt(n)
    print(f"N = {n:>9}: {hits.sum():>3} hits, estimate {hits.mean():.2e} +- {se:.1e}")
