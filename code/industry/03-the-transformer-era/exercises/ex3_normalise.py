"""Exercise 3: doubling times of the two counts, search hits and titles that contain the word,
fitted as a line through log2(count) on 2017-2021 and on 2021-2025."""
import numpy as np
from common import step

s = step("s08_literal.py")
for name, counts in (("search hits", s["hits"]), ("literal titles", s["counts"])):
    for a, b in ((2017, 2021), (2021, 2025)):
        years = np.arange(a, b + 1)
        slope = np.polyfit(years, np.log2([counts[y] for y in years]), 1)[0]
        print(f"{name:14} {a}-{b}: doubles every {1 / slope:.2f} years")
