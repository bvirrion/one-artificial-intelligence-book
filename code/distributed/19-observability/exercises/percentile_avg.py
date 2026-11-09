"""Exercise 2: the mean of per-worker p99s against the p99 of the pooled values, in two fleets of 1,000 workers."""
import numpy as np

rng = np.random.default_rng(2)
# a rack of 20 workers slow on every step; everyone ran 1,000 steps
rack = [rng.normal(210, 30, 1000) for _ in range(980)] + [rng.normal(900, 10, 1000) for _ in range(20)]
# 100 workers joined late and ran 10 steps each, one of them slow; the others ran 1,000 normal steps
late = [rng.normal(210, 30, 1000) for _ in range(900)] + [np.append(rng.normal(210, 30, 9), 900) for _ in range(100)]
for name, fleet in (("a slow rack", rack), ("late joiners", late)):
    mean_p99 = np.mean([np.percentile(t, 99) for t in fleet])
    pooled = np.percentile(np.concatenate(fleet), 99)
    print(f"{name:13} mean of the workers' p99s {mean_p99:6.1f}  p99 of the pooled values {pooled:6.1f}")
