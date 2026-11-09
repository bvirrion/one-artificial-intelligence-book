"""Exercise 4: a nightly suite of 100 tests of a correct engine, a year of nights, with and without Holm."""
import numpy as np
from lab.verify import holm

rng = np.random.default_rng(4)
raw = holm_nights = 0
for _ in range(365):
    p = rng.uniform(size=100)  # a correct engine: every p-value uniform
    raw += (p < 0.05).any()
    holm_nights += any(holm(p.tolist(), alpha=0.05))
print(f"nights with at least one alarm, each test at 5 %: {raw} of 365 (formula {365 * (1 - 0.95**100):.0f})")
print(f"nights with at least one alarm, Holm at 5 %: {holm_nights} of 365 (at most {365 * 0.05:.0f} expected)")
