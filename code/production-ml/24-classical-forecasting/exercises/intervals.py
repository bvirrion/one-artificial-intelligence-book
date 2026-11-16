"""Exercise 8: 80 % prediction intervals for Holt-Winters from the errors of the first
14 origins, by horizon, checked on the last 15."""
import numpy as np
from fkit import ORIGINS, H, holt_winters, y
from lab import forecasting

forecast, actual = forecasting.rolling_origin(y, holt_winters, ORIGINS, H)
rel = (actual - forecast) / forecast  # relative errors: stores differ in size
first, last = slice(0, 14), slice(14, None)
low, high = np.quantile(rel[first], [0.1, 0.9], axis=(0, 1))  # per horizon
inside = (rel[last] >= low) & (rel[last] <= high)
print(f"80 % intervals from origins 1-14, by horizon 1/7/14: [{low[0]:+.3f}, "
      f"{high[0]:+.3f}], [{low[6]:+.3f}, {high[6]:+.3f}], [{low[13]:+.3f}, {high[13]:+.3f}]")
print(f"coverage on origins 15-29: {inside.mean():.3f}; at the year-end origins "
      f"{inside[[i - 14 for i, o in enumerate(ORIGINS) if o >= 704]].mean():.3f}")
