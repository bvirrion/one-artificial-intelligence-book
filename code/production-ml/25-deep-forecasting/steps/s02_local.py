"""Forecasting 1,500 item-store series at once (chapter 25)."""
import numpy as np
from demand import ORIGINS, TIER, H, backtest, local_hw, mase
from lab import forecasting


def report(name, scores):
    """MASE over origins and series, overall and by tier of volume."""
    tiers = " ".join(f"{np.nanmean(scores[:, TIER == k]):6.3f}" for k in range(3))
    print(f"  {name:26s} {np.nanmean(scores):6.3f}   {tiers}")


print(f"{len(ORIGINS)} origins {ORIGINS}, {H} days ahead; MASE")
print(f"  {'':26s}    all   under 1 a day, 1 to 10, over 10")
report("seasonal naive", mase(backtest(forecasting.seasonal_naive)))
scores = mase(backtest(local_hw))  # 60 settings tried on each series at each origin
report("Holt-Winters, each series", scores)
print(f"  {60 * 1500 * len(ORIGINS):,} fits: 60 settings, 1,500 series, 5 origins")
short = np.isnan(scores).sum()
print(f"  series-origins without a score (under 28 days on sale, or none that differ): "
      f"{short}")
