"""Exercise 6: Liberman's summary says error rates fall by a fixed percentage each year. The
yearly factor of the winning error, its geometric mean, and how far each year is from it."""
import numpy as np
from common import step

s = step("s05_fixed.py")
series = s["winners"](s["rows"])
years = list(series)
factors = np.array([series[b] / series[a] for a, b in zip(years, years[1:], strict=False)])
mean = np.exp(np.log(factors).mean())
for y, f in zip(years[1:], factors, strict=True):
    print(f"{y}: x{f:.2f}  ({f / mean:.2f} of the mean factor)")
print(f"geometric mean x{mean:.3f} a year, {1 - mean:.1%} less each year; "
      f"range x{factors.min():.2f} to x{factors.max():.2f}")
print(f"without 2012: geometric mean x{np.exp(np.log(np.delete(factors, 1)).mean()):.3f}")
