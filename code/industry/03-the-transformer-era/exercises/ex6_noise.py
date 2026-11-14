"""Exercise 6: the generated family scored on 50 problems instead of 1,000, over 20 seeds:
the spread of exact match on eight digits at each size."""
import numpy as np
from common import step

s = step("s04_exact.py")
runs = np.array([s["exact"](s["answers"](seed)[:, :50], 8) for seed in range(20)])
for i, size in enumerate(s["SIZES"]):
    col = runs[:, i]
    print(f"size {size}: min {col.min():5.1%}  median {np.median(col):5.1%}  max {col.max():5.1%}")
