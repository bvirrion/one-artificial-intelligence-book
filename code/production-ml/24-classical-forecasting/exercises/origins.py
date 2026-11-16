"""Exercise 4: Holt-Winters against seasonal naive at each origin alone."""
import numpy as np
from fkit import holt_winters, scaled_errors, y
from lab import forecasting

hw = scaled_errors(y, holt_winters).mean(axis=(1, 2))  # MASE per origin
sn = scaled_errors(y, forecasting.seasonal_naive).mean(axis=(1, 2))
diff = sn - hw
print(f"Holt-Winters wins at {np.sum(diff > 0)} of {len(diff)} origins; "
      f"MASE gain from {diff.min():+.3f} to {diff.max():+.3f}, mean {diff.mean():+.3f}")
for k in (1, 3, 5, 10):  # the first k origins only
    print(f"  with the first {k:2d} origins: mean gain {diff[:k].mean():+.3f}")
half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
print(f"  with all {len(diff)}: {diff.mean():+.3f} +- {half:.3f}")
