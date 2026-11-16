"""Exercise 7: origins a week apart against origins six days apart. With weekly
origins every horizon lands on one weekday, so the score by horizon mixes the two."""
import numpy as np
from fkit import H, scaled_errors, y
from lab import forecasting, shopworld

for step in (7, 6):
    origins = range(548, 730 - H + 1, step)
    by_h = scaled_errors(y, forecasting.seasonal_naive, origins).mean(axis=(0, 1))
    days = [shopworld.weekday(np.array([o + h for o in origins])) for h in range(H)]
    same = sum(len(set(d.tolist())) == 1 for d in days)
    print(f"origins every {step} days ({len(origins)}): seasonal naive MASE by horizon")
    print("  " + " ".join(f"{v:.2f}" for v in by_h))
    print(f"  horizons on a single weekday: {same} of {H}; "
          f"days 1-7 range {by_h[:7].max() - by_h[:7].min():.2f}, "
          f"day 1 vs day 8 {by_h[0]:.2f} vs {by_h[7]:.2f}")
