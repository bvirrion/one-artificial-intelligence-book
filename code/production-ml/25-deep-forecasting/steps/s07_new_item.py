"""Forecasting 1,500 item-store series at once (chapter 25)."""
import numpy as np
from demand import ACTUAL, ITEM, LAUNCH, ORIGINS, backtest, forecasts, local_hw, mase
from lab import forecasting


def week_mean(x, h):
    """Every future day at the mean of the last 7."""
    return np.repeat(x[..., -7:].mean(axis=-1, keepdims=True), h, axis=-1)


CASES = [(i, item) for item in np.flatnonzero(LAUNCH)
         for i, o in enumerate(ORIGINS) if o - LAUNCH[item] == 7]  # one week on sale
METHODS = {"seasonal naive": backtest(forecasting.seasonal_naive),
           "mean of its first week": backtest(week_mean),
           "Holt-Winters, each series": backtest(local_hw),
           "LightGBM, all series": forecasts("gbm")[0],
           "LightGBM + item and store": forecasts("gbm", ids=True)[0],
           "LightGBM, whole-series scale": forecasts("gbm", leak=True)[0]}
for i, item in CASES:
    rows = ITEM == item
    sold = ACTUAL[i, rows].sum()
    print(f"item {item}, launched day {LAUNCH[item]}, forecast at day {ORIGINS[i]} for "
          f"20 stores: MAE, and total forecast / total sold ({sold:.0f})")
    for name, f in METHODS.items():
        err = np.abs(ACTUAL[i, rows] - f[i, rows]).mean()
        ratio = f[i, rows].sum() / sold
        print(f"  {name:30s} {err:6.2f}   {ratio:.2f}")
honest = np.nanmean(mase(METHODS["LightGBM, all series"]))
leaky = np.nanmean(mase(METHODS["LightGBM, whole-series scale"]))
print(f"all series, MASE: scaled by the 91 days before each origin {honest:.3f}, "
      f"by the whole series {leaky:.3f}")
