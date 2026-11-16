"""Forecasting 1,500 item-store series at once (chapter 25)."""
import numpy as np
from demand import ACTUAL, TIER, forecasts, mase

rows = TIER == 0  # the series that sell under one unit a day
sold = ACTUAL[:, rows]
print(f"{rows.sum()} series under 1 unit a day: {np.mean(sold == 0):.2f} of their "
      f"forecast days sell nothing, {np.mean(sold == 1):.2f} sell one, "
      f"{np.mean(sold >= 2):.2f} sell two or more")
mean = forecasts("gbm", ids=True)[0]
q50, q90 = (forecasts("gbm", ids=True, objective="quantile", alpha=a)[0]
            for a in (0.5, 0.9))
zero = np.zeros_like(mean)
print("  forecast                 MASE   share of days forecast below 0.5 unit")
for name, f in (("zero, every day", zero), ("squared-error model", mean),
                ("0.5 quantile", q50), ("0.9 quantile", q90)):
    print(f"  {name:22s} {np.nanmean(mase(f)[:, rows]):6.3f}   "
          f"{np.mean(f[:, rows] < 0.5):.2f}")
order = np.round(q90[:, rows])
served = np.minimum(sold, order).sum() / sold.sum()
print(f"  stocked to the 0.9 quantile: {np.mean(order):.2f} units a day, demand met in "
      f"full on {np.mean(sold <= order):.3f} of days, {served:.3f} of units")
