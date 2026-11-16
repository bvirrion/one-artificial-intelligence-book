"""Forecasting 1,500 item-store series at once (chapter 25)."""
import numpy as np
from demand import ORIGINS, TIER, H, backtest, forecasts, local_hw, mase
from lab import forecasting


def report(name, scores):
    """MASE over origins and series, overall and by tier of volume."""
    tiers = " ".join(f"{np.nanmean(scores[:, TIER == k]):6.3f}" for k in range(3))
    print(f"  {name:26s} {np.nanmean(scores):6.3f}   {tiers}")


def paired(a, b):
    """Mean of b - a per origin (over the series both score), and its spread."""
    gain = np.array([np.nanmean(b[i] - a[i]) for i in range(len(ORIGINS))])
    return f"{gain.mean():+.3f}, origins {gain.min():+.3f} to {gain.max():+.3f}"


print(f"{len(ORIGINS)} origins {ORIGINS}, {H} days ahead; MASE")
print(f"  {'':26s}    all   under 1 a day, 1 to 10, over 10")
report("seasonal naive", mase(backtest(forecasting.seasonal_naive)))
local = mase(backtest(local_hw))  # 60 settings tried on each series at each origin
report("Holt-Winters, each series", local)
glob = mase(forecasts("gbm")[0])  # one LightGBM an origin, fitted on every series
report("LightGBM, all series", glob)
print(f"  LightGBM minus Holt-Winters: {paired(local, glob)}")
for k, name in enumerate(("under 1 a day", "1 to 10", "over 10")):
    a, b = local[:, TIER == k], glob[:, TIER == k]
    better = (b < a)[~np.isnan(a) & ~np.isnan(b)].mean()
    print(f"  {name:13s}: LightGBM better on {better:.2f} of series-origins, "
          f"{paired(a, b)}")
