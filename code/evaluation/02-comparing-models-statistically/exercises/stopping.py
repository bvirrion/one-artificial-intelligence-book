"""Exercise 5: peeking. No difference at all; look after every batch and stop at p < alpha."""
import numpy as np
from lab.evalstats import paired_diff

rng = np.random.default_rng(11)
q, total = 0.145, 2000
for looks in (1, 5, 10, 20, 40):
    sizes = [total * (i + 1) // looks for i in range(looks)]
    hits, strict = 0, 0
    for _ in range(2000):
        d = rng.choice([1.0, -1.0, 0.0], size=total, p=[q / 2, q / 2, 1 - q])
        ps = [paired_diff(d[:n], np.zeros(n)).p for n in sizes]
        hits += min(ps) < 0.05
        strict += min(ps) < 0.05 / looks  # each look at 0.05 / looks
    print(f"{looks:2} looks  stop at p < 0.05: {hits / 2000:.3f}   at p < 0.05/looks: {strict / 2000:.3f}")
