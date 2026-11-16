"""Forecasting 1,500 item-store series at once (chapter 25)."""
import numpy as np
from demand import ACTUAL, ITEM, LAUNCH, ORIGINS, STORE, TIER, Y, forecasts


def pinball(actual, q, tau):
    """Mean pinball loss of quantile forecasts q at level tau."""
    miss = actual - q
    return np.mean(np.maximum(tau * miss, (tau - 1) * miss))


def coverage(q):
    """Share of days whose sales are at or below q, overall and by tier."""
    tiers = " ".join(f"{np.mean(ACTUAL[:, TIER == k] <= q[:, TIER == k]):.3f}"
                     for k in range(3))
    return f"{np.mean(ACTUAL <= q):.3f}   {tiers}"


mean = forecasts("gbm", ids=True)[0]  # trained on squared error
q50, q90 = (forecasts("gbm", ids=True, objective="quantile", alpha=a)[0]
            for a in (0.5, 0.9))
print("days at or below the forecast: all, then under 1 a day, 1 to 10, over 10")
for name, f in (("squared-error model", mean), ("0.5 quantile", q50),
                ("0.9 quantile", q90)):
    print(f"  {name:20s} {coverage(f)}")
print("pinball loss at 0.5 and at 0.9 (units)")
for name, f in (("squared-error model", mean), ("0.5 quantile", q50),
                ("0.9 quantile", q90)):
    print(f"  {name:20s} {pinball(ACTUAL, f, 0.5):.3f}   {pinball(ACTUAL, f, 0.9):.3f}")
i, item = 1, 30  # item 30, launched on day 653, from origin 660
s = np.flatnonzero((ITEM == item) & (STORE == 0))[0]
print(f"store 0, item {item} (launched day {LAUNCH[item]}), from day {ORIGINS[i]}:")
print("  day sold median 0.9")
for k in range(14):
    print(f"  {ORIGINS[i] + k} {Y[s, ORIGINS[i] + k]:.0f} {q50[i, s, k]:.1f} "
          f"{q90[i, s, k]:.1f}")
