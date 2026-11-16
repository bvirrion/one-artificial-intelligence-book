"""Exercise 5: MASE by horizon for the local and global forecasters."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from demand import ACTUAL, ITEM, LAUNCH, ORIGINS, Y, backtest, forecasts, local_hw  # noqa: E402
from lab import forecasting  # noqa: E402

scale = np.array([[forecasting.seasonal_scale(Y[s, LAUNCH[ITEM[s]]:o])
                   if o - LAUNCH[ITEM[s]] >= 28 else np.nan for s in range(len(Y))]
                  for o in ORIGINS])
scale[scale == 0] = np.nan
for name, f in (("Holt-Winters, each series", backtest(local_hw)),
                ("LightGBM + item and store", forecasts("gbm", ids=True)[0]),
                ("its 0.5 quantile", forecasts("gbm", ids=True, objective="quantile",
                                               alpha=0.5)[0])):
    by_h = np.nanmean(np.abs(ACTUAL - f) / scale[..., None], axis=(0, 1))
    print(f"{name:26s} " + " ".join(f"{v:.2f}" for v in by_h))
